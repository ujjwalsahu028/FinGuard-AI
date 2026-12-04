"""Payment KPIs for FinGuard's synthetic SGD transaction fixtures."""

import os
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
REPORT_ROOT = Path(os.environ.get("FINGUARD_REPORT_ROOT", PROJECT_DIR / "reports")).resolve()
REPORT_DIR = REPORT_ROOT / "phase1"
SYNTHETIC_SOURCE = "Synthetic transactions (SGD)"
COMMISSION_RATES = {"Wallet": 0.015, "Card": 0.025, "Bank": 0.010}
KPI_DEFINITIONS = (
    "Success and failure rates divide the respective outcome count by all "
    "attempts. Total transaction value sums all attempted amounts in SGD. "
    "Estimated commission applies Wallet 1.5%, Card 2.5%, and Bank 1.0% "
    "to successful amounts only."
)


def payment_kpis(transactions: pd.DataFrame, *, by: str | None = None) -> pd.DataFrame:
    """Return one row overall, or one row per group, with unrounded KPIs."""
    successful = transactions["status"].eq("Success").fillna(False)
    failed = transactions["status"].eq("Failed").fillna(False)
    rates = transactions["payment_method"].map(COMMISSION_RATES)
    unknown_methods = transactions.loc[successful & rates.isna(), "payment_method"]
    if not unknown_methods.empty:
        raise ValueError(f"Missing commission rates for {unknown_methods.unique().tolist()}")

    amount = transactions["amount"]
    rows = pd.DataFrame({
        "successful_transactions": successful.astype(int),
        "failed_transactions": failed.astype(int),
        "total_volume": amount,
        "successful_volume": amount.where(successful, 0),
        "failed_volume": amount.where(failed, 0),
        "estimated_revenue": (amount * rates).where(successful, 0),
    })
    rows["total_transactions"] = 1
    if by is None:
        summary = rows.sum().to_frame().T
    else:
        summary = rows.groupby(transactions[by], dropna=False, observed=True).sum()

    attempts = summary["total_transactions"].where(summary["total_transactions"].ne(0))
    summary["success_rate"] = 100 * summary["successful_transactions"] / attempts
    summary["failure_rate"] = 100 * summary["failed_transactions"] / attempts
    summary["data_source"] = SYNTHETIC_SOURCE
    return summary
