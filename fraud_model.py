"""Compare a logistic fraud baseline with a fixed amount rule."""

import argparse
import json
import math
from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from fraud_benchmark import evaluate_alerts, read_amounts
from fraud_data import REQUIRED_COLUMNS, fraud_windows, parse_timestamps, validate_events


L2_PENALTY = 0.01


@dataclass(frozen=True)
class FraudLogisticFit:
    center: pd.Series
    scale: pd.Series
    weights: np.ndarray

    def predict_log_odds(self, features: pd.DataFrame) -> np.ndarray:
        columns = self.center.index
        standardized = (features.loc[:, columns] - self.center) / self.scale
        return self.weights[0] + standardized.to_numpy() @ self.weights[1:]

    def explain(self, features: pd.DataFrame) -> dict[str, object]:
        """Exact interventional SHAP in log-odds relative to the training mean."""
        if len(features) != 1:
            raise ValueError("An explanation requires exactly one transaction.")
        # The training mean maps to zero under the fitted standardization.
        standardized = (features.loc[:, self.center.index].iloc[0] - self.center) / self.scale
        contributions = standardized * self.weights[1:]
        baseline = float(self.weights[0])
        log_odds = float(self.predict_log_odds(features)[0])
        return {
            "method": "Exact interventional linear SHAP",
            "background": "Mean of the transformed features on reviewed training rows",
            "output_units": "log-odds",
            "baseline_log_odds": baseline,
            "baseline_score": float(expit(baseline)),
            "feature_contributions": {name: float(value) for name, value in contributions.items()},
            "prediction_log_odds": log_odds,
            "prediction_score": float(expit(log_odds)),
        }


def fit_logistic(feature: np.ndarray, target: np.ndarray) -> np.ndarray:
    design = np.column_stack((np.ones(len(feature)), feature))

    def loss_and_gradient(weights):
        logits = design @ weights
        loss = np.mean(np.logaddexp(0, logits) - target * logits)
        gradient = design.T @ (expit(logits) - target) / len(target)
        loss += L2_PENALTY * np.sum(weights[1:] ** 2) / 2
        gradient[1:] += L2_PENALTY * weights[1:]
        return loss, gradient

    result = minimize(loss_and_gradient, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Logistic model fitting did not converge.")
    return result.x


def fit_fraud_logistic(training_features: pd.DataFrame, target: np.ndarray) -> FraudLogisticFit:
    center = training_features.mean()
    scale = training_features.std(ddof=0)
    retained = scale.index[scale.gt(0)]
    if retained.empty:
        raise ValueError("At least one scoring feature must vary across reviewed training rows.")
    center, scale = center[retained], scale[retained]
    standardized = (training_features.loc[:, retained] - center) / scale
    return FraudLogisticFit(center, scale, fit_logistic(standardized.to_numpy(), target))


def prior_transactions_24h(
    entity: pd.Series, event_at: pd.Series, event_available_at: pd.Series | None = None
) -> pd.Series:
    """Count event times in [event_at - 24 hours, event_at) for each entity."""
    ids = entity.astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any():
        raise ValueError("The scoring entity column must be nonempty on every transaction.")

    events = pd.DataFrame({
        "entity": ids.reset_index(drop=True),
        "event_at": event_at.reset_index(drop=True),
    })
    if event_available_at is not None:
        events["event_available_at"] = event_available_at.reset_index(drop=True)
    events = events.sort_values("event_at")
    counts = np.zeros(len(events), dtype=int)
    for _, group in events.groupby("entity", sort=False):
        if event_available_at is not None:
            arrivals = iter(group.sort_values("event_available_at")[
                ["event_at", "event_available_at"]
            ].itertuples(index=False, name=None))
            arrival = next(arrivals, None)
            seen = []
            for time, batch in group.groupby("event_at", sort=False):
                simultaneous = 0
                while arrival is not None and arrival[1] <= time:
                    heappush(seen, arrival[0])
                    simultaneous += arrival[0] == time
                    arrival = next(arrivals, None)
                lower = time - pd.Timedelta(hours=24)
                while seen and seen[0] < lower:
                    heappop(seen)
                counts[batch.index] = len(seen) - simultaneous
            continue
        times = group["event_at"]
        start = times.searchsorted(times - pd.Timedelta(hours=24), side="left")
        end = times.searchsorted(times, side="left")
        counts[group.index] = end - start
    return pd.Series(counts, index=entity.index)


def fraud_scoring_features(
    events: pd.DataFrame, event_at: pd.Series, amount: pd.Series, entity_column: str | None,
) -> pd.DataFrame:
    features = pd.DataFrame({"log1p_amount_sgd": np.log1p(amount)})
    if entity_column is not None:
        if entity_column not in events or entity_column in REQUIRED_COLUMNS | {
            "amount_sgd", "status", "event_available_at"
        }:
            raise ValueError("entity_column must name an additional pseudonymous scoring-time field.")
        history_available_at = None
        if "event_available_at" in events:
            history_available_at = parse_timestamps(events["event_available_at"], "event_available_at")
            if history_available_at.isna().any() or history_available_at.lt(event_at).any():
                raise ValueError("event_available_at must be present and at or after event_at on every row.")
        features["log1p_prior_transactions_24h"] = np.log1p(
            prior_transactions_24h(events[entity_column], event_at, history_available_at)
        )
    return features


def fit_reviewed_fraud(
    features: pd.DataFrame, labels: pd.Series, available_at: pd.Series,
    train: pd.Series, cutoff: pd.Timestamp,
) -> tuple[FraudLogisticFit, int, int]:
    training_rows = train & labels.notna() & available_at.le(cutoff)
    target = labels[training_rows].astype(int).to_numpy()
    positives = int(target.sum())
    negatives = len(target) - positives
    if not positives or not negatives:
        raise ValueError("Training requires reviewed fraud and non-fraud labels available by train_end.")
    return fit_fraud_logistic(features.loc[training_rows], target), positives, negatives


def compare_fraud_baselines(
    events: pd.DataFrame,
    *,
    threshold_sgd: float,
    score_threshold: float,
    train_end: str,
    validation_end: str,
    as_of: str,
    entity_column: str | None = None,
    explain_transaction_id: str | None = None,
) -> dict[str, object]:
    if not math.isfinite(threshold_sgd) or threshold_sgd <= 0:
        raise ValueError("threshold_sgd must be finite and greater than zero.")
    if not 0 < score_threshold < 1:
        raise ValueError("score_threshold must be between zero and one, exclusive.")

    event_at, labels, available_at = validate_events(events)
    amount = read_amounts(events)
    windows = fraud_windows(event_at, train_end=train_end, validation_end=validation_end, as_of=as_of)
    train, train_cutoff = windows["train"]
    test, test_cutoff = windows["test"]
    features = fraud_scoring_features(events, event_at, amount, entity_column)
    model, positives, negatives = fit_reviewed_fraud(features, labels, available_at, train, train_cutoff)
    retained = model.center.index.tolist()
    scores = expit(model.predict_log_odds(features.loc[test]))
    model_alerts = pd.Series(False, index=events.index)
    model_alerts.loc[test] = scores >= score_threshold
    evaluation = {"test": test, "labels": labels, "available_at": available_at, "cutoff": test_cutoff}
    result = {
        "features": retained,
        "features_dropped_as_constant_in_training": [name for name in features if name not in retained],
        "l2_penalty": L2_PENALTY,
        "train_cutoff_utc": train_cutoff.isoformat(),
        "training_confirmed_fraud": positives,
        "training_confirmed_non_fraud": negatives,
        "test_start_utc": windows["validation"][1].isoformat(),
        "test_end_utc": test_cutoff.isoformat(),
        "amount_rule": {
            "threshold_sgd": threshold_sgd,
            **evaluate_alerts(alerted=amount.ge(threshold_sgd), **evaluation),
        },
        "logistic": {
            "score_threshold": score_threshold,
            **evaluate_alerts(alerted=model_alerts, **evaluation),
        },
    }
    if explain_transaction_id is not None:
        ids = events["transaction_id"].astype("string").str.strip()
        row = features.loc[test & ids.eq(explain_transaction_id.strip())]
        if row.empty:
            raise ValueError("The explanation transaction ID must belong to the held-out test window.")
        result["explanation"] = model.explain(row)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--threshold-sgd", type=float, required=True)
    parser.add_argument("--score-threshold", type=float, required=True)
    parser.add_argument("--train-end", required=True)
    parser.add_argument("--validation-end", required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--entity-column", help="Pseudonymous scoring-time ID for the optional 24-hour count")
    parser.add_argument("--explain-transaction-id", help="Explain one transaction in the held-out test window")
    parser.add_argument("--data-source", choices=("synthetic", "reviewed"), required=True)
    args = parser.parse_args()
    try:
        events = pd.read_csv(args.csv, dtype="string", keep_default_na=False, na_values=[""])
        comparison = compare_fraud_baselines(
            events,
            threshold_sgd=args.threshold_sgd,
            score_threshold=args.score_threshold,
            train_end=args.train_end,
            validation_end=args.validation_end,
            as_of=args.as_of,
            entity_column=args.entity_column,
            explain_transaction_id=args.explain_transaction_id,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"data_source": args.data_source, **comparison}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
