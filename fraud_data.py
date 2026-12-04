"""Validate transaction events and reviewed fraud labels at a fixed cutoff."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {"transaction_id", "event_at", "fraud_label", "label_available_at"}


def parse_timestamps(values: pd.Series, field: str) -> pd.Series:
    present = values.notna()
    timestamps = pd.to_datetime(values, format="ISO8601", utc=True, errors="coerce")
    has_offset = values.astype("string").str.contains(r"(?:Z|[+-]\d{2}:\d{2})$", na=False)
    if (present & (timestamps.isna() | ~has_offset)).any():
        raise ValueError(f"{field} must contain ISO 8601 timestamps with an explicit UTC offset.")
    return timestamps


def parse_cutoff(value: str, field: str) -> pd.Timestamp:
    cutoff = parse_timestamps(pd.Series([value]), field).iat[0]
    if pd.isna(cutoff):
        raise ValueError(f"{field} is required.")
    return cutoff


def validate_events(events: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    missing = REQUIRED_COLUMNS.difference(events.columns)
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(sorted(missing))}.")

    ids = events["transaction_id"].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("transaction_id must be nonempty and unique.")
    event_at = parse_timestamps(events["event_at"], "event_at")
    available_at = parse_timestamps(events["label_available_at"], "label_available_at")
    if event_at.isna().any():
        raise ValueError("event_at is required on every row.")

    labels = events["fraud_label"].astype("string")
    labeled = labels.notna()
    if (labeled & ~labels.isin(["0", "1"])).any():
        raise ValueError("fraud_label must be 0, 1, or blank.")
    if (labeled != available_at.notna()).any():
        raise ValueError("fraud_label and label_available_at must both be present or both be blank.")
    if (available_at < event_at).any():
        raise ValueError("label_available_at cannot precede event_at.")
    return event_at, labels, available_at


def count_labels(
    in_scope: pd.Series,
    labels: pd.Series,
    available_at: pd.Series,
    cutoff: pd.Timestamp,
) -> dict[str, int | bool]:
    known = in_scope & labels.notna() & (available_at <= cutoff)
    positive = int((known & labels.eq("1")).sum())
    negative = int((known & labels.eq("0")).sum())
    return {
        "in_scope_without_available_label": int((in_scope & ~known).sum()),
        "confirmed_fraud": positive,
        "confirmed_non_fraud": negative,
        "has_both_classes_at_cutoff": positive > 0 and negative > 0,
    }


def assess_fraud_data(events: pd.DataFrame, as_of: str) -> dict[str, int | bool]:
    """Count labels available at the cutoff without exposing transaction records."""
    event_at, labels, available_at = validate_events(events)
    cutoff = parse_cutoff(as_of, "as_of")
    in_scope = event_at <= cutoff
    return {
        "transactions": len(events),
        "events_after_cutoff": int((~in_scope).sum()),
        **count_labels(in_scope, labels, available_at, cutoff),
    }


def fraud_windows(
    event_at: pd.Series, *, train_end: str, validation_end: str, as_of: str
) -> dict[str, tuple[pd.Series, pd.Timestamp]]:
    train_cutoff = parse_cutoff(train_end, "train_end")
    validation_cutoff = parse_cutoff(validation_end, "validation_end")
    test_cutoff = parse_cutoff(as_of, "as_of")
    if not train_cutoff < validation_cutoff < test_cutoff:
        raise ValueError("Cutoffs must satisfy train_end < validation_end < as_of.")

    return {
        "train": (event_at < train_cutoff, train_cutoff),
        "validation": (event_at.ge(train_cutoff) & event_at.lt(validation_cutoff), validation_cutoff),
        "test": (event_at.ge(validation_cutoff) & event_at.lt(test_cutoff), test_cutoff),
    }


def audit_fraud_splits(
    events: pd.DataFrame,
    *,
    train_end: str,
    validation_end: str,
    as_of: str,
    entity_column: str | None = None,
) -> dict[str, object]:
    """Audit disjoint event windows using only labels known at each window's cutoff."""
    event_at, labels, available_at = validate_events(events)
    windows = fraud_windows(event_at, train_end=train_end, validation_end=validation_end, as_of=as_of)
    _, test_cutoff = windows["test"]
    result: dict[str, object] = {
        "transactions": len(events),
        "events_at_or_after_as_of": int(event_at.ge(test_cutoff).sum()),
        "splits": {
            name: {
                "transactions": int(mask.sum()),
                "cutoff_utc": cutoff.isoformat(),
                "labels_available_after_cutoff": int((mask & (available_at > cutoff)).sum()),
                "unresolved_labels": int((mask & labels.isna()).sum()),
                **count_labels(mask, labels, available_at, cutoff),
            }
            for name, (mask, cutoff) in windows.items()
        },
    }
    if entity_column is not None:
        if entity_column not in events or entity_column in REQUIRED_COLUMNS:
            raise ValueError("entity_column must name an additional pseudonymous entity field in the CSV.")
        ids = events[entity_column].astype("string").str.strip()
        identified = ids.notna() & ids.ne("").fillna(False)
        all_entities = {}
        labeled_entities = {}
        coverage = {}
        for name, (mask, cutoff) in windows.items():
            known = mask & labels.notna() & (available_at <= cutoff)
            all_entities[name] = set(ids[mask & identified])
            labeled_entities[name] = set(ids[known & identified])
            coverage[name] = {
                "distinct_entities": len(all_entities[name]),
                "transactions_without_entity": int((mask & ~identified).sum()),
                "labeled_transactions_without_entity": int((known & ~identified).sum()),
            }
        result["entity_overlap"] = {
            "coverage": coverage,
            "shared_entities": {
                f"{left}_and_{right}": {
                    "all_events": len(all_entities[left] & all_entities[right]),
                    "events_with_available_labels": len(labeled_entities[left] & labeled_entities[right]),
                }
                for left, right in combinations(windows, 2)
            },
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Transaction event and reviewed label CSV")
    parser.add_argument("--as-of", required=True, help="Label cutoff as an ISO 8601 timestamp with offset")
    parser.add_argument("--train-end", help="Exclusive event-time boundary for training")
    parser.add_argument("--validation-end", help="Exclusive event-time boundary for validation")
    parser.add_argument("--entity-column", help="Optional pseudonymous entity column for overlap counts")
    args = parser.parse_args()
    if (args.train_end is None) != (args.validation_end is None):
        parser.error("--train-end and --validation-end must be used together.")
    if args.entity_column is not None and args.train_end is None:
        parser.error("--entity-column requires both split boundaries.")
    try:
        events = pd.read_csv(args.csv, dtype="string", keep_default_na=False, na_values=[""])
        if args.train_end is None:
            assessment = assess_fraud_data(events, args.as_of)
        else:
            assessment = audit_fraud_splits(
                events,
                train_end=args.train_end,
                validation_end=args.validation_end,
                as_of=args.as_of,
                entity_column=args.entity_column,
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(assessment, indent=2))


if __name__ == "__main__":
    main()
