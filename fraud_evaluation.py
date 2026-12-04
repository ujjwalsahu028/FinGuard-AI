"""Build a reproducible offline fraud evaluation from a labeled event snapshot."""

import argparse
import hashlib
import json
import math
import sys
from decimal import Decimal
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.special import expit

from fraud_benchmark import evaluate_alerts, ratio, read_amounts
from fraud_data import audit_fraud_splits, fraud_windows, validate_events
from fraud_model import L2_PENALTY, fit_reviewed_fraud, fraud_scoring_features


def ranking_metrics(scores: pd.Series, labels: pd.Series) -> dict[str, object]:
    """Calculate PR areas after grouping tied scores into one threshold."""
    target = labels.to_numpy(dtype=int)
    positives = int(target.sum())
    negatives = len(target) - positives
    if not positives or not negatives:
        return {"pr_auc_trapezoidal": None, "average_precision": None}
    values = scores.to_numpy(dtype=float)
    order = np.argsort(-values, kind="stable")
    cuts = np.r_[np.flatnonzero(np.diff(values[order])), len(order) - 1]
    tp = np.cumsum(target[order])[cuts]
    recall = np.r_[0.0, tp / positives]
    precision = np.r_[1.0, tp / (cuts + 1)]
    return {
        "pr_auc_trapezoidal": float(np.trapezoid(precision, recall)),
        "average_precision": float(np.sum(np.diff(recall) * precision[1:])),
    }


def calibration_metrics(scores: pd.Series, labels: pd.Series) -> dict[str, object]:
    """Show reliability of the raw logistic scores on the reviewed subset."""
    edges = np.linspace(0, 1, 11)
    values = scores.to_numpy(dtype=float)
    target = labels.to_numpy(dtype=int)
    indexes = np.minimum(np.searchsorted(edges, values, side="right") - 1, 9)
    bins = []
    for index in range(10):
        selected = indexes == index
        count = int(selected.sum())
        bins.append({
            "lower": float(edges[index]),
            "upper": float(edges[index + 1]),
            "reviewed_count": count,
            "mean_score": float(values[selected].mean()) if count else None,
            "observed_fraud_fraction": float(target[selected].mean()) if count else None,
        })
    return {
        "brier_score": float(np.mean((values - target) ** 2)) if len(target) else None,
        "reliability_bins": bins,
    }


def capacity_limit(transaction_count: int, fraction: float) -> int:
    return int(Decimal(str(fraction)) * transaction_count)


def capacity_policy(validation_scores: pd.Series, fraction: float) -> dict[str, object]:
    """Choose the largest inclusive score group that keeps validation within capacity."""
    budget = capacity_limit(len(validation_scores), fraction)
    counts = validation_scores.value_counts().sort_index(ascending=False).cumsum()
    eligible = counts[counts <= budget]
    return {
        "validation_transactions": len(validation_scores),
        "validation_alert_budget": budget,
        "validation_alerts": int(eligible.iloc[-1]) if not eligible.empty else 0,
        "threshold": float(eligible.index[-1]) if not eligible.empty else None,
        "policy": (
            "unavailable_empty_validation" if validation_scores.empty else
            "no_alerts" if eligible.empty else "score_at_or_above_threshold"
        ),
    }


def operating_point(
    scores: pd.Series, threshold: float | None, mask: pd.Series, cutoff: pd.Timestamp,
    labels: pd.Series, available_at: pd.Series, fp_cost: float | None,
) -> dict[str, object]:
    alerted = scores.ge(threshold) if threshold is not None else pd.Series(False, index=scores.index)
    metrics = evaluate_alerts(alerted=alerted, test=mask, labels=labels, available_at=available_at, cutoff=cutoff)
    counts = metrics["reviewed_confusion_matrix"]
    tp, fp, fn = (counts[key] for key in ("true_positive", "false_positive", "false_negative"))
    unreviewed_alerts = metrics["alerts"] - metrics["reviewed_alerts"]
    metrics["reviewed_f1"] = ratio(2 * tp, 2 * tp + fp + fn)
    metrics["unreviewed_alerts"] = unreviewed_alerts
    metrics["false_positive_cost_sgd"] = None if fp_cost is None else {
        "per_false_positive": fp_cost,
        "observed_reviewed_cost": fp_cost * fp,
        "upper_bound_if_every_unreviewed_alert_is_a_false_positive": fp_cost * (fp + unreviewed_alerts),
    }
    return metrics


def evaluate_fraud(
    events: pd.DataFrame, *, train_end: str, validation_end: str, as_of: str,
    threshold_sgd: float, score_threshold: float, capacity: float, fp_cost: float | None,
    data_source: str, entity_column: str | None = None,
) -> dict[str, object]:
    if data_source not in {"synthetic", "reviewed"}:
        raise ValueError("data_source must be synthetic or reviewed.")
    if not math.isfinite(threshold_sgd) or threshold_sgd <= 0:
        raise ValueError("threshold_sgd must be finite and greater than zero.")
    if not 0 < score_threshold < 1 or not 0 <= capacity <= 1:
        raise ValueError("score_threshold must be in (0, 1) and capacity in [0, 1].")
    if fp_cost is not None and (not math.isfinite(fp_cost) or fp_cost < 0):
        raise ValueError("False-positive cost must be finite and nonnegative.")
    event_at, labels, available_at = validate_events(events)
    if data_source == "reviewed" and entity_column and "event_available_at" not in events:
        raise ValueError("Reviewed evaluations using entity history require event_available_at.")
    amount = read_amounts(events)
    windows = fraud_windows(event_at, train_end=train_end, validation_end=validation_end, as_of=as_of)
    audit = audit_fraud_splits(
        events, train_end=train_end, validation_end=validation_end, as_of=as_of,
        entity_column=entity_column,
    )
    train, train_cutoff = windows["train"]
    validation, _ = windows["validation"]
    test, test_cutoff = windows["test"]
    features = fraud_scoring_features(events, event_at, amount, entity_column)
    fit, positives, negatives = fit_reviewed_fraud(features, labels, available_at, train, train_cutoff)
    logistic_scores = pd.Series(np.nan, index=events.index, dtype=float)
    scored = validation | test
    logistic_scores.loc[scored] = expit(fit.predict_log_odds(features.loc[scored]))
    reviewed = test & labels.notna() & available_at.le(test_cutoff)
    test_budget = capacity_limit(int(test.sum()), capacity)

    models = {}
    for name, scores, threshold in (
        ("amount_rule", amount, threshold_sgd),
        ("logistic", logistic_scores, score_threshold),
    ):
        policy = capacity_policy(scores[validation], capacity)
        baseline = {
            "reviewed_ranking": ranking_metrics(scores[reviewed], labels[reviewed]),
            "calibration": calibration_metrics(scores[reviewed], labels[reviewed]) if name == "logistic" else None,
            "fixed_threshold": {
                "threshold": threshold,
                **operating_point(scores, threshold, test, test_cutoff, labels, available_at, fp_cost),
            },
            "capacity_policy": policy,
            "capacity_test": None,
        }
        if validation.any():
            capacity_result = operating_point(
                scores, policy["threshold"], test, test_cutoff, labels, available_at, fp_cost
            )
            baseline["capacity_test"] = {
                **capacity_result,
                "test_alert_budget_at_target_fraction": test_budget,
                "alerts_above_test_budget": max(0, capacity_result["alerts"] - test_budget),
            }
        models[name] = baseline

    history_policy = "disabled"
    if entity_column:
        history_policy = (
            "Use only strictly earlier events visible by scoring time"
            if "event_available_at" in events else "Synthetic events assumed visible at event_at"
        )
    return {
        "report_version": 1,
        "data_source": data_source,
        "purpose": (
            "Synthetic pipeline demonstration only" if data_source == "synthetic"
            else "Offline evaluation of caller-designated reviewed data"
        ),
        "configuration": {
            "review_capacity_fraction": capacity,
            "false_positive_cost_per_alert_sgd": fp_cost,
            "entity_column": entity_column,
            "history_availability": history_policy,
            "l2_penalty": L2_PENALTY,
        },
        "split_audit": audit,
        "training": {
            "features": fit.center.index.tolist(),
            "features_dropped_as_constant": [name for name in features if name not in fit.center.index],
            "reviewed_fraud": positives,
            "reviewed_non_fraud": negatives,
        },
        "test": {
            "reviewed_fraud_fraction": ratio(int(labels[reviewed].eq("1").sum()), int(reviewed.sum())),
            "models": models,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file for the aggregate report")
    parser.add_argument("--train-end", required=True)
    parser.add_argument("--validation-end", required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--threshold-sgd", type=float, required=True)
    parser.add_argument("--score-threshold", type=float, required=True)
    parser.add_argument("--review-capacity", type=float, required=True, help="Fraction of transactions, from 0 to 1")
    parser.add_argument("--false-positive-cost-sgd", type=float)
    parser.add_argument("--entity-column")
    parser.add_argument("--data-source", choices=("synthetic", "reviewed"), required=True)
    parser.add_argument("--label-provenance", help="Approved source/policy reference for reviewed data")
    args = parser.parse_args()
    if args.data_source == "reviewed" and not (args.label_provenance or "").strip():
        parser.error("Reviewed evaluation requires --label-provenance.")
    try:
        content = args.csv.read_bytes()
        events = pd.read_csv(BytesIO(content), dtype="string", keep_default_na=False, na_values=[""])
        report = evaluate_fraud(
            events, train_end=args.train_end, validation_end=args.validation_end, as_of=args.as_of,
            threshold_sgd=args.threshold_sgd, score_threshold=args.score_threshold,
            capacity=args.review_capacity, fp_cost=args.false_positive_cost_sgd,
            entity_column=args.entity_column, data_source=args.data_source,
        )
        report["provenance"] = {
            "input_sha256": hashlib.sha256(content).hexdigest(),
            "label_provenance": args.label_provenance,
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        }
        encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8", newline="\n") as file:
            file.write(encoded)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Evaluation report written to {args.output}")


if __name__ == "__main__":
    main()
