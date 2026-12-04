import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import payment_database
import payment_kpis as payments


KPI_COLUMNS = ["success_rate", "failure_rate", "total_volume", "estimated_revenue"]
WORKBOOK_METRICS = [
    "Success Rate (%)",
    "Failure Rate (%)",
    "Total Transaction Value (SGD)",
    "Estimated Commission Revenue (SGD)",
]


class PaymentKpiTests(unittest.TestCase):
    def test_denominator_includes_other_outcomes_and_fees_exclude_them(self):
        rows = pd.DataFrame({
            "country": ["Singapore"] * 5,
            "status": ["Success", "Success", "Success", "Failed", "Pending"],
            "payment_method": ["Wallet", "Card", "Bank", "Card", "Wallet"],
            "amount": [100, 200, 300, 400, 500],
        })

        overall = payments.payment_kpis(rows).iloc[0]
        grouped = payments.payment_kpis(rows, by="country").loc["Singapore"]
        for result in (overall, grouped):
            self.assertEqual(result[KPI_COLUMNS].tolist(), [60, 20, 1500, 9.5])
            self.assertEqual(result.data_source, payments.SYNTHETIC_SOURCE)

    def test_empty_fixture_has_zero_amounts_and_undefined_rates(self):
        empty = pd.DataFrame(columns=["status", "payment_method", "amount"])
        result = payments.payment_kpis(empty).iloc[0]
        self.assertEqual(result.total_volume, 0)
        self.assertEqual(result.estimated_revenue, 0)
        self.assertTrue(pd.isna(result.success_rate))
        self.assertTrue(pd.isna(result.failure_rate))

    def test_unmapped_successful_method_cannot_silently_understate_revenue(self):
        rows = pd.DataFrame({"status": ["Success"], "payment_method": ["Other"], "amount": [100]})
        with self.assertRaisesRegex(ValueError, "Missing commission rates"):
            payments.payment_kpis(rows)

    def test_sql_python_csv_and_workbooks_agree(self):
        transactions = pd.read_csv(payments.PROJECT_DIR / "transactions_cleaned.csv")
        overall = payments.payment_kpis(transactions).iloc[0]
        python_by_country = payments.payment_kpis(transactions, by="country").sort_index()
        python_by_method = payments.payment_kpis(transactions, by="payment_method").sort_index()
        db = payment_database.SQL_REPORT_DIR / "finguard_advanced.db"

        with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
            sql = pd.read_sql_query("""
                SELECT 100.0 * COUNT(CASE WHEN status = 'Success' THEN 1 END)
                           / COUNT(*) AS success_rate,
                       100.0 * COUNT(CASE WHEN status = 'Failed' THEN 1 END)
                           / COUNT(*) AS failure_rate,
                       SUM(amount) AS total_volume,
                       SUM(CASE WHEN status = 'Success' THEN amount * commission_rate
                                ELSE 0 END) AS estimated_revenue
                FROM transactions
                JOIN payment_methods USING (payment_method)
            """, conn).iloc[0]
        for column in KPI_COLUMNS:
            with self.subTest(kpi=column):
                self.assertAlmostEqual(sql[column], overall[column], places=6)

        for directory, name, by, expected in [
            (payments.REPORT_DIR, "country_analysis.csv", "country", python_by_country),
            (payments.REPORT_DIR, "payment_method_analysis.csv", "payment_method", python_by_method),
            (payment_database.SQL_REPORT_DIR, "executive_business_report.csv", "country", python_by_country.round(2)),
        ]:
            with self.subTest(report=name):
                exported = pd.read_csv(directory / name, index_col=by).sort_index()
                pd.testing.assert_frame_equal(exported[KPI_COLUMNS], expected[KPI_COLUMNS])
                self.assertTrue(exported.data_source.eq(payments.SYNTHETIC_SOURCE).all())

        workbook = pd.read_excel(
            payments.REPORT_DIR / "FinGuard_Management_Report.xlsx",
            sheet_name="Executive Summary",
            index_col="Metric",
        )
        for label, column in zip(WORKBOOK_METRICS, KPI_COLUMNS, strict=True):
            self.assertAlmostEqual(workbook.at[label, "Value"], overall[column], places=6)
        executive = pd.read_excel(payment_database.SQL_REPORT_DIR / "FinGuard_Executive_Report.xlsx")
        executive = executive.set_index("country").sort_index()
        pd.testing.assert_frame_equal(executive[KPI_COLUMNS], python_by_country[KPI_COLUMNS].round(2))


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(payments.PROJECT_DIR / "app.py"), default_timeout=30)

    def test_default_filtered_and_empty_views(self):
        self.app.run()
        self.assertFalse(self.app.exception)
        headers = {header.value for header in self.app.header}
        self.assertTrue({"Executive Overview", "Report Center", "Navigation"} <= headers)
        self.assertIn("Business Impact Simulator", {item.value for item in self.app.subheader})
        self.assert_metrics("92.14%", "7.86%", "SGD 24,828,656.70", "SGD 380,651.68")

        self.app.multiselect(key="countries").set_value(["Singapore"])
        self.app.multiselect(key="methods").set_value(["Card"]).run()
        self.assertFalse(self.app.exception)
        self.assert_metrics("90.17%", "9.83%", "SGD 1,333,534.02", "SGD 30,156.19")

        self.app.multiselect(key="countries").set_value([]).run()
        self.assertFalse(self.app.exception)
        self.assertIn("No transactions match", self.app.warning[0].value)

    def assert_metrics(self, success, failure, value, revenue):
        metrics = {metric.label: metric.value for metric in self.app.metric}
        self.assertEqual(metrics["Success Rate"], success)
        self.assertEqual(metrics["Observed Success Rate"], success)
        self.assertEqual(metrics["Failure Rate"], failure)
        self.assertEqual(metrics["Total Transaction Value"], value)
        self.assertEqual(metrics["Estimated Commission Revenue"], revenue)

    def test_missing_reports_leave_dashboard_and_navigation_available(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(payments, "REPORT_DIR", Path(directory)),
                patch.object(payment_database, "SQL_REPORT_DIR", Path(directory) / "sql"),
            ):
                self.app.run()
        self.assertFalse(self.app.exception)
        self.assertIn("Report Center", {header.value for header in self.app.header})
        self.assertTrue(any("ab_testing.py" in alert.value for alert in self.app.warning))


    def test_sql_download_prefers_phase_two_and_falls_back_per_file(self):
        with tempfile.TemporaryDirectory() as directory:
            phase_one = Path(directory) / "phase1"
            phase_two = Path(directory) / "phase2"
            phase_one.mkdir()
            phase_two.mkdir()
            executive = "FinGuard_Executive_Report.xlsx"
            revenue = "revenue_contribution_report.csv"
            (phase_one / executive).write_bytes(b"phase one executive")
            (phase_two / executive).write_bytes(b"phase two executive")
            (phase_one / revenue).write_bytes(b"phase one revenue")
            with (
                patch.object(payments, "REPORT_DIR", phase_one),
                patch.object(payment_database, "SQL_REPORT_DIR", phase_two),
                patch.object(st, "download_button", wraps=st.download_button) as download,
            ):
                self.app.run()
            self.assertFalse(self.app.exception)
            calls = {call.kwargs.get("file_name"): call.kwargs for call in download.call_args_list}
            self.assertEqual(calls[executive]["data"], b"phase two executive")
            self.assertEqual(calls[executive]["help"], "Phase 2 synthetic SQL report")
            self.assertEqual(calls[revenue]["data"], b"phase one revenue")
            self.assertEqual(calls[revenue]["help"], "Phase 1 synthetic report")


if __name__ == "__main__":
    unittest.main()
