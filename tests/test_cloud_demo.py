import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from cloud.demo_assets import ASSET_ROOT, DEMO_FILES, read_demo_assets


ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "cloud" / "streamlit_app.py"


class PublicDemoTests(unittest.TestCase):
    def test_manifest_covers_only_the_synthetic_allowlist_and_rejects_tampering(self):
        bundle = read_demo_assets(ROOT)
        self.assertEqual(set(bundle), DEMO_FILES)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copytree(ROOT / ASSET_ROOT, root / ASSET_ROOT)
            shutil.copyfile(ROOT / "transactions_cleaned.csv", root / "transactions_cleaned.csv")
            self.assertEqual(read_demo_assets(root), bundle)
            (root / "transactions_cleaned.csv").write_bytes(b"unapproved fixture")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                read_demo_assets(root)
            manifest = root / ASSET_ROOT / "manifest.json"
            mutated = json.loads(manifest.read_text())
            mutated["files"]["private.csv"] = mutated["files"]["transactions_cleaned.csv"]
            manifest.write_text(json.dumps(mutated))
            with self.assertRaisesRegex(ValueError, "file list"):
                read_demo_assets(root)

    def test_public_ui_ignores_local_report_root_and_disables_ollama(self):
        demo = AppTest.from_file(str(ENTRYPOINT), default_timeout=30)
        with (
            patch.dict(os.environ, {
                "FINGUARD_OLLAMA_MODEL": "must-not-run",
                "FINGUARD_REPORT_ROOT": "unapproved-local-root",
            }),
            patch("payment_kpis.REPORT_DIR", ROOT / "unapproved-local-root"),
            patch("payment_database.SQL_REPORT_DIR", ROOT / "unapproved-local-root"),
            patch("analytics_assistant.model_intent") as model,
        ):
            demo.run()
            self.assertFalse(demo.exception)
            self.assertFalse(demo.warning)
            self.assertEqual(len(demo.get("download_button")), 9)
            metrics = {metric.label: metric.value for metric in demo.metric}
            self.assertEqual(metrics["Success Rate"], "92.14%")
            self.assertEqual(metrics["Absolute Uplift"], "2.80 pp")
            self.assertIn("Reference model score", metrics)
            demo.chat_input(key="analytics_question").set_value("Show the source files").run()
            self.assertFalse(demo.exception)
            model.assert_not_called()
            self.assertTrue(any("I can answer aggregate questions" in node.value for node in demo.markdown))

    def test_missing_bundle_fails_closed_with_generic_message(self):
        with patch("cloud.demo_assets.read_demo_assets", side_effect=OSError("private path example")):
            demo = AppTest.from_file(str(ENTRYPOINT), default_timeout=30).run()
        self.assertFalse(demo.exception)
        self.assertEqual(len(demo.error), 1)
        self.assertIn("could not be verified", demo.error[0].value)
        self.assertNotIn("private path", demo.error[0].value)
        self.assertEqual(len(demo.get("download_button")), 0)
