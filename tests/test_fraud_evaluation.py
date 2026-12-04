import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fraud_evaluation import calibration_metrics, capacity_policy, evaluate_fraud, ranking_metrics
from fraud_model import fraud_scoring_features, prior_transactions_24h


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/fraud_evaluation_synthetic.csv"
OPTIONS = {
    "train_end": "2026-06-10T00:00:00Z",
    "validation_end": "2026-06-20T00:00:00Z",
    "as_of": "2026-06-30T00:00:00Z",
    "threshold_sgd": 500,
    "score_threshold": 0.5,
    "capacity": 0.34,
    "fp_cost": 12,
    "data_source": "synthetic",
    "entity_column": "entity_id",
}


class FraudEvaluationTests(unittest.TestCase):
    def test_tied_scores_and_calibration_bins(self):
        label = pd.Series(["1", "0", "1", "0"])
        scores = pd.Series([0.9, 0.8, 0.8, 0.1])
        result = ranking_metrics(scores, label)
        self.assertAlmostEqual(result["average_precision"], 5 / 6)
        self.assertAlmostEqual(result["pr_auc_trapezoidal"], 11 / 12)
        self.assertEqual(result, ranking_metrics(scores.iloc[[0, 2, 1, 3]], label.iloc[[0, 2, 1, 3]]))
        self.assertIsNone(ranking_metrics(scores, pd.Series(["0"] * 4))["average_precision"])
        reliability = calibration_metrics(pd.Series([1.0, 0.25]), pd.Series(["1", "0"]))
        self.assertAlmostEqual(reliability["brier_score"], 0.03125)
        self.assertEqual(reliability["reliability_bins"][-1]["reviewed_count"], 1)
        self.assertIsNone(reliability["reliability_bins"][0]["mean_score"])

    def test_capacity_does_not_split_tied_scores(self):
        points = pd.Series([0.9, 0.8, 0.8, 0.2])
        self.assertEqual(capacity_policy(points, 0.5)["threshold"], 0.9)
        self.assertEqual(capacity_policy(points, 0.5)["validation_alerts"], 1)
        self.assertEqual(capacity_policy(pd.Series([0.9, 0.9]), 0.5)["policy"], "no_alerts")
        self.assertEqual(capacity_policy(pd.Series([], dtype=float), 0.5)["policy"], "unavailable_empty_validation")

    def test_history_excludes_late_arrivals_and_same_time_events(self):
        time = pd.to_datetime([
            "2026-06-20T00:00:00Z", "2026-06-20T00:10:00Z",
            "2026-06-20T00:30:00Z", "2026-06-20T00:30:00Z", "2026-06-21T00:00:00Z",
        ], utc=True).to_series(index=range(5))
        visible = time.copy()
        visible.iloc[0] = time.iloc[2]
        counts = prior_transactions_24h(pd.Series(["entity"] * 5), time, visible)
        self.assertEqual(counts.tolist(), [0, 0, 2, 2, 4])

        data = pd.read_csv(FIXTURE, dtype="string")
        data.loc[0, "event_available_at"] = "2026-06-08T07:59:00Z"
        with self.assertRaisesRegex(ValueError, "at or after event_at"):
            fraud_scoring_features(
                data, pd.to_datetime(data["event_at"], utc=True),
                data["amount_sgd"].astype(float), "entity_id"
            )

    def test_report_reconciles_labels_metrics_cost_and_threshold_provenance(self):
        events = pd.read_csv(FIXTURE, dtype="string")
        report = evaluate_fraud(events, **OPTIONS)
        self.assertEqual(report["purpose"], "Synthetic pipeline demonstration only")
        self.assertEqual(report["training"]["reviewed_non_fraud"], 4)
        audit = report["split_audit"]
        self.assertEqual([audit["splits"][name]["transactions"] for name in ("train", "validation", "test")], [8, 6, 8])
        self.assertEqual(audit["splits"]["test"]["labels_available_after_cutoff"], 1)
        self.assertEqual(audit["splits"]["test"]["unresolved_labels"], 1)
        self.assertEqual(audit["entity_overlap"]["shared_entities"]["train_and_test"]["all_events"], 3)
        amount = report["test"]["models"]["amount_rule"]
        output = amount["fixed_threshold"]
        self.assertEqual(output["reviewed_confusion_matrix"], {
            "true_positive": 2, "false_positive": 1, "false_negative": 1, "true_negative": 2,
        })
        self.assertEqual(output["reviewed_f1"], 2 / 3)
        self.assertEqual(output["false_positive_cost_sgd"], {
            "per_false_positive": 12,
            "observed_reviewed_cost": 12,
            "upper_bound_if_every_unreviewed_alert_is_a_false_positive": 24,
        })
        self.assertIsNone(amount["calibration"])
        self.assertEqual(amount["capacity_policy"]["threshold"], 610)
        self.assertEqual(amount["capacity_test"]["alerts_above_test_budget"], 1)
        logistic = report["test"]["models"]["logistic"]
        self.assertEqual(sum(b["reviewed_count"] for b in logistic["calibration"]["reliability_bins"]), 6)
        events.loc[events["transaction_id"].eq("s01"), ["fraud_label", "amount_sgd"]] = ["1", "480"]
        rerun = evaluate_fraud(events, **OPTIONS)
        for name in ("amount_rule", "logistic"):
            self.assertEqual(report["test"]["models"][name]["capacity_policy"], rerun["test"]["models"][name]["capacity_policy"])
        with self.assertRaisesRegex(ValueError, "require event_available_at"):
            evaluate_fraud(events.drop(columns="event_available_at"), **{**OPTIONS, "data_source": "reviewed"})

    def test_cli_repeat_is_byte_identical_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"report-{i}.json" for i in range(2)]
            command = [
                sys.executable, "-B", str(ROOT / "fraud_evaluation.py"), str(FIXTURE),
                "--train-end", OPTIONS["train_end"], "--validation-end", OPTIONS["validation_end"],
                "--as-of", OPTIONS["as_of"], "--threshold-sgd", "500", "--score-threshold", "0.5",
                "--review-capacity", "0.34", "--false-positive-cost-sgd", "12",
                "--entity-column", "entity_id", "--data-source", "synthetic", "--output",
            ]
            for path in paths:
                subprocess.run([*command, str(path)], check=True, capture_output=True)
            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
            text = paths[0].read_text()
            self.assertNotIn("synthetic-a", text)
            self.assertEqual(json.loads(text)["data_source"], "synthetic")
            self.assertEqual(subprocess.run([*command, str(paths[0])], capture_output=True).returncode, 2)
            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
