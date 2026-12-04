"""Evaluate a fixed amount rule on the held-out fraud test window."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_data import fraud_windows, validate_events


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def read_amounts(events: pd.DataFrame) -> pd.Series:
    if "amount_sgd" not in events:
        raise ValueError("Missing required field: amount_sgd.")
    amounts = pd.to_numeric(events["amount_sgd"], errors="coerce")
    if amounts.isna().any() or not np.isfinite(amounts).all() or amounts.le(0).any():
        raise ValueError("amount_sgd must be finite and greater than zero on every row.")
    return amounts.astype(float)


def evaluate_alerts(
    *, alerted: pd.Series, test: pd.Series, labels: pd.Series,
    available_at: pd.Series, cutoff: pd.Timestamp,
) -> dict[str, object]:
    reviewed = test & labels.notna() & available_at.le(cutoff)
    alerted = test & alerted
    positive = reviewed & labels.eq("1").fillna(False)
    negative = reviewed & labels.eq("0").fillna(False)
    true_positive = int((alerted & positive).sum())
    false_positive = int((alerted & negative).sum())
    false_negative = int((~alerted & positive).sum())
    true_negative = int((~alerted & negative).sum())
    test_count = int(test.sum())
    alert_count = int(alerted.sum())
    reviewed_count = int(reviewed.sum())
    reviewed_alert_count = true_positive + false_positive
    return {
        "test_transactions": test_count,
        "alerts": alert_count,
        "alert_rate": ratio(alert_count, test_count),
        "reviewed_transactions": reviewed_count,
        "reviewed_alerts": reviewed_alert_count,
        "label_coverage": ratio(reviewed_count, test_count),
        "alert_label_coverage": ratio(reviewed_alert_count, alert_count),
        "reviewed_confusion_matrix": {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
        },
        "reviewed_precision": ratio(true_positive, reviewed_alert_count),
        "reviewed_recall": ratio(true_positive, true_positive + false_negative),
    }


def evaluate_amount_rule(
    events: pd.DataFrame,
    *,
    threshold_sgd: float,
    train_end: str,
    validation_end: str,
    as_of: str,
) -> dict[str, object]:
    """Count alerts on all test events and accuracy metrics on reviewed events only."""
    if not math.isfinite(threshold_sgd) or threshold_sgd <= 0:
        raise ValueError("threshold_sgd must be finite and greater than zero.")
    event_at, labels, available_at = validate_events(events)
    amounts = read_amounts(events)
    windows = fraud_windows(event_at, train_end=train_end, validation_end=validation_end, as_of=as_of)
    test, cutoff = windows["test"]
    return {
        "rule": "Alert when amount_sgd is at or above the fixed threshold",
        "threshold_sgd": threshold_sgd,
        "test_start_utc": windows["validation"][1].isoformat(),
        "test_end_utc": cutoff.isoformat(),
        **evaluate_alerts(
            alerted=amounts.ge(threshold_sgd), test=test, labels=labels,
            available_at=available_at, cutoff=cutoff,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--threshold-sgd", type=float, required=True)
    parser.add_argument("--train-end", required=True)
    parser.add_argument("--validation-end", required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--data-source", choices=("synthetic", "reviewed"), required=True)
    args = parser.parse_args()
    try:
        events = pd.read_csv(args.csv, dtype="string", keep_default_na=False, na_values=[""])
        metrics = evaluate_amount_rule(
            events,
            threshold_sgd=args.threshold_sgd,
            train_end=args.train_end,
            validation_end=args.validation_end,
            as_of=args.as_of,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"data_source": args.data_source, **metrics}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
