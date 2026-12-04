import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from streamlit.testing.v1 import AppTest

from fraud_demo import EXAMPLES, synthetic_explanation
from fraud_model import FraudLogisticFit, compare_fraud_baselines


class FraudExplainabilityTests(unittest.TestCase):
    def test_exact_values_match_interventional_coalitions_in_log_odds(self):
        background = pd.DataFrame({"amount": [1.0, 3.0, 8.0], "history": [2.0, 4.0, 9.0]})
        row = pd.DataFrame({"history": [6.0], "amount": [2.0]})
        model = FraudLogisticFit(background.mean(), background.std(ddof=0), np.array([0.3, 1.2, 0.7]))
        explanation = model.explain(row)

        def coalition(names):
            masked = background.copy()
            for name in names:
                masked[name] = row[name].iloc[0]
            return model.predict_log_odds(masked).mean()

        empty = coalition([])
        both = coalition(["amount", "history"])
        self.assertAlmostEqual(explanation["baseline_log_odds"], empty)
        for feature, other in (("amount", "history"), ("history", "amount")):
            expected = 0.5 * (coalition([feature]) - empty + both - coalition([other]))
            self.assertAlmostEqual(explanation["feature_contributions"][feature], expected)
        self.assertAlmostEqual(empty + sum(explanation["feature_contributions"].values()), both)
        self.assertAlmostEqual(explanation["prediction_score"], expit(both))
        self.assertAlmostEqual(explanation["baseline_score"], expit(empty))
        self.assertNotAlmostEqual(explanation["baseline_score"], expit(model.predict_log_odds(background)).mean())

    def test_pipeline_explains_only_held_out_rows_and_keeps_constant_features_dropped(self):
        rows = [
            ("train-a", "2026-06-01T00:00:00Z", "0", "2026-06-02T00:00:00Z", 80, "a"),
            ("train-b", "2026-06-01T00:00:00Z", "1", "2026-06-02T00:00:00Z", 900, "b"),
            ("test-a", "2026-06-21T00:00:00Z", None, None, 500, "c"),
        ]
        frame = pd.DataFrame(rows, columns=[
            "transaction_id", "event_at", "fraud_label", "label_available_at", "amount_sgd", "entity_id",
        ])
        options = dict(
            threshold_sgd=500, score_threshold=0.5, train_end="2026-06-10T00:00:00Z",
            validation_end="2026-06-20T00:00:00Z", as_of="2026-06-30T00:00:00Z",
            entity_column="entity_id",
        )
        result = compare_fraud_baselines(frame, explain_transaction_id="test-a", **options)
        explained = result["explanation"]
        self.assertEqual(set(explained["feature_contributions"]), {"log1p_amount_sgd"})
        self.assertEqual(result["features_dropped_as_constant_in_training"], ["log1p_prior_transactions_24h"])
        self.assertAlmostEqual(
            explained["baseline_log_odds"] + sum(explained["feature_contributions"].values()),
            explained["prediction_log_odds"],
        )
        with self.assertRaisesRegex(ValueError, "held-out test window"):
            compare_fraud_baselines(frame, explain_transaction_id="train-a", **options)

    def test_synthetic_demo_uses_a_common_training_reference(self):
        examples = [synthetic_explanation(name)[0] for name in EXAMPLES]
        self.assertEqual(len({case["baseline_score"] for case in examples}), 1)
        self.assertEqual(len({case["prediction_score"] for case in examples}), len(EXAMPLES))
        for case in examples:
            self.assertEqual(
                set(case["feature_contributions"]), {"log1p_amount_sgd", "log1p_prior_transactions_24h"}
            )
            self.assertAlmostEqual(
                case["baseline_log_odds"] + sum(case["feature_contributions"].values()),
                case["prediction_log_odds"],
            )

    def test_streamlit_demo_switches_examples_and_preserves_existing_metrics(self):
        path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(path), default_timeout=30).run()
        self.assertFalse(app.exception)
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Success Rate"], "92.14%")
        self.assertTrue(any("Synthetic prototype" in caption.value for caption in app.caption))
        app.selectbox(key="fraud_shap_example").set_value("Moderate amount, two recent transactions").run()
        self.assertFalse(app.exception)
        updated = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(updated["Reference model score"], metrics["Reference model score"])
        self.assertNotEqual(updated["Example model score"], metrics["Example model score"])
        self.assertIn("SHAP contribution (log-odds)", app.table[-1].value.columns)
