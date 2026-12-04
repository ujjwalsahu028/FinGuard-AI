import unittest
from unittest.mock import patch

import pandas as pd

import fraud_model


class FraudModelTests(unittest.TestCase):
    def compare(self, rows, entity_column=None):
        columns = [
            "transaction_id", "event_at", "fraud_label", "label_available_at", "amount_sgd"
        ]
        if entity_column:
            columns.append(entity_column)
        frame = pd.DataFrame(rows, columns=columns)
        return fraud_model.compare_fraud_baselines(
            frame,
            threshold_sgd=500,
            score_threshold=0.5,
            train_end="2026-06-10T00:00:00Z",
            validation_end="2026-06-20T00:00:00Z",
            as_of="2026-06-30T00:00:00Z",
            entity_column=entity_column,
        )

    def test_entity_counts_use_only_strictly_prior_events_in_24_hour_window(self):
        entity = pd.Series(["a", "a", "b", "a", "a", "a"])
        event_at = pd.to_datetime(pd.Series([
            "2026-06-02T00:00:00Z", "2026-06-01T00:00:00Z", "2026-06-02T00:00:00Z",
            "2026-06-02T00:00:00Z", "2026-06-02T00:01:00Z", "2026-06-03T00:01:01Z",
        ]), utc=True)
        counts = fraud_model.prior_transactions_24h(entity, event_at)
        self.assertEqual(counts.tolist(), [1, 0, 0, 1, 2, 0])

    def test_model_can_fit_entity_history_when_amount_is_constant(self):
        rows = [
            ("1", "2026-06-01T00:00:00Z", "0", "2026-06-01T00:00:00Z", 100, "entity-a"),
            ("2", "2026-06-01T00:01:00Z", "1", "2026-06-01T00:02:00Z", 100, "entity-a"),
            ("3", "2026-06-20T00:00:00Z", pd.NA, pd.NA, 100, "entity-b"),
            ("4", "2026-06-20T00:01:00Z", "1", "2026-06-21T00:00:00Z", 100, "entity-b"),
        ]
        result = self.compare(rows, entity_column="entity_id")
        self.assertEqual(result["features"], ["log1p_prior_transactions_24h"])
        self.assertEqual(result["features_dropped_as_constant_in_training"], ["log1p_amount_sgd"])
        self.assertEqual(result["logistic"]["alerts"], 1)
        self.assertEqual(result["logistic"]["reviewed_recall"], 1)
        with self.assertRaisesRegex(ValueError, "pseudonymous scoring-time"):
            self.compare(rows, entity_column="status")

    def test_fits_only_available_training_labels_and_compares_same_test_rows(self):
        early = "2026-06-01T00:00:00Z"
        train_review = "2026-06-05T00:00:00Z"
        test_time = "2026-06-20T00:00:00Z"
        test_review = "2026-06-25T00:00:00Z"
        rows = [
            ("n1", early, "0", train_review, 10),
            ("n2", early, "0", train_review, 20),
            ("p1", early, "1", train_review, 900),
            ("p2", early, "1", train_review, 1000),
            ("late", early, "0", test_review, 99999),
            ("validation", "2026-06-11T00:00:00Z", "1", test_review, 90000),
            ("tp", test_time, "1", test_review, 900),
            ("tn", test_time, "0", test_review, 20),
            ("unknown", test_time, pd.NA, pd.NA, 1000),
        ]
        with patch.object(fraud_model, "fit_logistic", wraps=fraud_model.fit_logistic) as fit:
            result = self.compare(rows)
        training, labels = fit.call_args.args
        self.assertEqual(labels.tolist(), [0, 0, 1, 1])
        self.assertAlmostEqual(training.mean(), 0)
        self.assertAlmostEqual(training.std(), 1)
        for model in ("amount_rule", "logistic"):
            metrics = result[model]
            self.assertEqual(metrics["test_transactions"], 3)
            self.assertEqual(metrics["reviewed_transactions"], 2)
            self.assertEqual(metrics["alerts"], 2)
            self.assertEqual(metrics["reviewed_precision"], 1)
            self.assertEqual(metrics["reviewed_recall"], 1)

    def test_requires_both_classes_available_during_training(self):
        event = "2026-06-01T00:00:00Z"
        rows = [
            ("1", event, "0", event, 100),
            ("2", event, "1", "2026-06-11T00:00:00Z", 800),
        ]
        with self.assertRaisesRegex(ValueError, "available by train_end"):
            self.compare(rows)
