import json
import unittest
from pathlib import Path

import pandas as pd

from fraud_data import assess_fraud_data, audit_fraud_splits


CUTOFF = "2026-06-30T00:00:00Z"
COLUMNS = ["transaction_id", "event_at", "fraud_label", "label_available_at"]


class FraudDataTests(unittest.TestCase):
    def test_entity_overlap_counts_available_labels_and_missing_ids(self):
        rows = [
            ("1", "2026-06-01T00:00:00Z", "1", "2026-06-02T00:00:00Z", "account-A"),
            ("2", "2026-06-02T00:00:00Z", "0", "2026-06-12T00:00:00Z", "account-B"),
            ("3", "2026-06-10T00:00:00Z", "0", "2026-06-11T00:00:00Z", " account-A "),
            ("4", "2026-06-11T00:00:00Z", "1", "2026-06-12T00:00:00Z", "account-B"),
            ("5", "2026-06-21T00:00:00Z", "0", "2026-06-22T00:00:00Z", "account-B"),
            ("6", "2026-06-22T00:00:00Z", "1", "2026-06-23T00:00:00Z", " "),
            ("7", "2026-06-22T00:00:00Z", pd.NA, pd.NA, pd.NA),
            ("8", "2026-07-01T00:00:00Z", "0", "2026-07-02T00:00:00Z", "account-A"),
        ]
        events = pd.DataFrame(rows, columns=[*COLUMNS, "entity_id"])
        settings = {
            "train_end": "2026-06-10T00:00:00Z",
            "validation_end": "2026-06-20T00:00:00Z",
            "as_of": CUTOFF,
        }
        result = audit_fraud_splits(events, entity_column="entity_id", **settings)
        overlap = result["entity_overlap"]
        self.assertEqual(overlap["shared_entities"], {
            "train_and_validation": {"all_events": 2, "events_with_available_labels": 1},
            "train_and_test": {"all_events": 1, "events_with_available_labels": 0},
            "validation_and_test": {"all_events": 1, "events_with_available_labels": 1},
        })
        self.assertEqual(overlap["coverage"]["test"], {
            "distinct_entities": 1,
            "transactions_without_entity": 2,
            "labeled_transactions_without_entity": 1,
        })
        self.assertNotIn("account-A", json.dumps(result))
        self.assertNotIn("account-B", json.dumps(result))
        self.assertNotIn("entity_overlap", audit_fraud_splits(events, **settings))
        for column in ("unknown", "transaction_id"):
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "entity_column"):
                audit_fraud_splits(events, entity_column=column, **settings)

    def test_split_audit_keeps_events_disjoint_and_excludes_late_labels(self):
        rows = [
            ("1", "2026-06-01T00:00:00Z", "1", "2026-06-10T00:00:00Z"),
            ("2", "2026-06-09T00:00:00Z", "0", "2026-06-11T00:00:00Z"),
            ("3", "2026-06-10T00:00:00Z", "0", "2026-06-20T00:00:00Z"),
            ("4", "2026-06-20T00:00:00Z", "1", "2026-06-29T00:00:00Z"),
            ("5", "2026-06-21T00:00:00Z", "0", "2026-07-01T00:00:00Z"),
            ("6", CUTOFF, "0", CUTOFF),
        ]
        result = audit_fraud_splits(
            pd.DataFrame(rows, columns=COLUMNS),
            train_end="2026-06-10T00:00:00Z",
            validation_end="2026-06-20T00:00:00Z",
            as_of=CUTOFF,
        )
        train, validation, test = (result["splits"][name] for name in ("train", "validation", "test"))
        self.assertEqual(result["events_at_or_after_as_of"], 1)
        self.assertEqual([part["transactions"] for part in (train, validation, test)], [2, 1, 2])
        self.assertEqual(
            [part["in_scope_without_available_label"] for part in (train, validation, test)], [1, 0, 1]
        )
        self.assertEqual([part["confirmed_fraud"] for part in (train, validation, test)], [1, 0, 1])
        self.assertEqual([part["confirmed_non_fraud"] for part in (train, validation, test)], [0, 1, 0])

    def test_split_audit_rejects_unordered_cutoffs_and_accepts_empty_windows(self):
        events = pd.DataFrame(columns=COLUMNS)
        with self.assertRaisesRegex(ValueError, "Cutoffs must satisfy"):
            audit_fraud_splits(events, train_end=CUTOFF, validation_end=CUTOFF, as_of=CUTOFF)
        result = audit_fraud_splits(
            events,
            train_end="2026-06-10T00:00:00Z",
            validation_end="2026-06-20T00:00:00Z",
            as_of=CUTOFF,
        )
        self.assertTrue(all(not split["has_both_classes_at_cutoff"] for split in result["splits"].values()))

    def test_existing_synthetic_fixture_has_no_fraud_label_contract(self):
        path = Path(__file__).resolve().parents[1] / "transactions_cleaned.csv"
        with self.assertRaisesRegex(ValueError, "event_at, fraud_label, label_available_at"):
            assess_fraud_data(pd.read_csv(path), CUTOFF)

    def test_only_counts_reviews_available_at_cutoff(self):
        rows = [
            ("001", "2026-06-01T00:00:00Z", "1", "2026-06-20T00:00:00Z"),
            ("002", "2026-06-01T00:00:00Z", "0", "2026-06-30T05:30:00+05:30"),
            ("003", "2026-06-01T00:00:00Z", "0", "2026-07-01T00:00:00Z"),
            ("004", "2026-06-01T00:00:00Z", pd.NA, pd.NA),
            ("005", "2026-07-01T00:00:00Z", pd.NA, pd.NA),
        ]
        result = assess_fraud_data(pd.DataFrame(rows, columns=COLUMNS), CUTOFF)
        self.assertEqual(result, {
            "transactions": 5,
            "events_after_cutoff": 1,
            "in_scope_without_available_label": 2,
            "confirmed_fraud": 1,
            "confirmed_non_fraud": 1,
            "has_both_classes_at_cutoff": True,
        })

    def test_rejects_invalid_review_data(self):
        event = "2026-06-01T00:00:00Z"
        cases = [
            (("1", event, "2", event), "fraud_label must be"),
            (("1", event, "1", pd.NA), "must both be present"),
            (("1", event, "1", "2026-05-31T00:00:00Z"), "cannot precede"),
            (("1", "2026-06-01T00:00:00", "0", event), "explicit UTC offset"),
        ]
        for row, error in cases:
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, error):
                assess_fraud_data(pd.DataFrame([row], columns=COLUMNS), CUTOFF)
        duplicate = ("1", event, "1", event)
        with self.assertRaisesRegex(ValueError, "nonempty and unique"):
            assess_fraud_data(pd.DataFrame([duplicate, duplicate], columns=COLUMNS), CUTOFF)
