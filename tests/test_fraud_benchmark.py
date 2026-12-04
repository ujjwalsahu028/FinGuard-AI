import unittest

import pandas as pd

from fraud_benchmark import evaluate_amount_rule


class FraudBenchmarkTests(unittest.TestCase):
    def evaluate(self, rows, threshold=500):
        events = pd.DataFrame(rows, columns=[
            "transaction_id", "event_at", "fraud_label", "label_available_at", "amount_sgd"
        ])
        return evaluate_amount_rule(
            events,
            threshold_sgd=threshold,
            train_end="2026-06-10T00:00:00Z",
            validation_end="2026-06-20T00:00:00Z",
            as_of="2026-06-30T00:00:00Z",
        )

    def test_alert_volume_includes_unreviewed_but_accuracy_does_not(self):
        test_time = "2026-06-20T00:00:00Z"
        reviewed = "2026-06-25T00:00:00Z"
        rows = [
            ("validation", "2026-06-19T00:00:00Z", "1", reviewed, 700),
            ("tp", test_time, "1", reviewed, 500),
            ("fp", test_time, "0", reviewed, 600),
            ("fn", test_time, "1", reviewed, 200),
            ("tn", test_time, "0", reviewed, 300),
            ("late", test_time, "1", "2026-07-01T00:00:00Z", 900),
            ("unresolved", test_time, pd.NA, pd.NA, 100),
            ("future", "2026-06-30T00:00:00Z", pd.NA, pd.NA, 600),
        ]
        result = self.evaluate(rows)
        self.assertEqual(result["test_transactions"], 6)
        self.assertEqual(result["alerts"], 3)
        self.assertEqual(result["alert_rate"], 0.5)
        self.assertEqual(result["reviewed_transactions"], 4)
        self.assertEqual(result["alert_label_coverage"], 2 / 3)
        self.assertEqual(result["reviewed_precision"], 0.5)
        self.assertEqual(result["reviewed_recall"], 0.5)
        self.assertEqual(result["reviewed_confusion_matrix"], {
            "true_positive": 1, "false_positive": 1, "false_negative": 1, "true_negative": 1
        })

    def test_undefined_metrics_are_null(self):
        result = self.evaluate([("1", "2026-06-20T00:00:00Z", pd.NA, pd.NA, 100)])
        self.assertEqual(result["label_coverage"], 0)
        self.assertIsNone(result["reviewed_precision"])
        self.assertIsNone(result["reviewed_recall"])
        self.assertIsNone(self.evaluate([])["alert_rate"])

    def test_invalid_threshold_and_amounts_are_rejected(self):
        for threshold in [0, float("inf"), float("nan")]:
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "threshold_sgd"):
                self.evaluate([], threshold=threshold)
        for amount in [0, "invalid", float("inf"), pd.NA]:
            with self.subTest(amount=amount), self.assertRaisesRegex(ValueError, "amount_sgd"):
                self.evaluate([("1", "2026-06-20T00:00:00Z", pd.NA, pd.NA, amount)])
