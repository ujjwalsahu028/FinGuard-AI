import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from payment_kpis import KPI_DEFINITIONS, PROJECT_DIR, REPORT_DIR, SYNTHETIC_SOURCE, payment_kpis

REPORT_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(PROJECT_DIR / "transactions_cleaned.csv")

print("\n===== FINGUARD AI - EDA REPORT =====")

kpis = payment_kpis(df).iloc[0]
total_transactions = int(kpis.total_transactions)
success_rate = kpis.success_rate
failure_rate = kpis.failure_rate
total_volume = kpis.total_volume
successful_volume = kpis.successful_volume
failed_volume = kpis.failed_volume
estimated_revenue = kpis.estimated_revenue
average_amount = df["amount"].mean()
print(SYNTHETIC_SOURCE)

print("\n===== BUSINESS KPI REPORT =====")

print(f"Total Transactions: {total_transactions:,}")

print(f"Successful Transactions: {int(kpis.successful_transactions):,}")

print(f"Failed Transactions: {int(kpis.failed_transactions):,}")

print(f"Success Rate: {success_rate:.2f}%")

print(f"Failure Rate: {failure_rate:.2f}%")

print(f"Total Attempted Volume: SGD {total_volume:,.2f}")

print(f"Successful Volume: SGD {successful_volume:,.2f}")

print(f"Failed Volume: SGD {failed_volume:,.2f}")

print(f"Average Transaction: SGD {average_amount:,.2f}")

print(f"Estimated Revenue: SGD {estimated_revenue:,.2f}")
plt.figure(figsize=(10, 5))

plt.hist(
    df["amount"],
    bins=30,
    color="steelblue",
    edgecolor="black"
)

plt.title("FinGuard AI - Transaction Amount Distribution")

plt.xlabel("Transaction Amount (SGD)")

plt.ylabel("Number of Transactions")

plt.tight_layout()

plt.show()
# Country-wise business analysis

country_analysis = payment_kpis(df, by="country")
country_analysis["average_amount"] = df.groupby("country")["amount"].mean()

country_analysis = country_analysis.sort_values(
    "estimated_revenue", ascending=False
)

print("\n===== COUNTRY-WISE ANALYSIS =====")

print(country_analysis.round(2))
plt.figure(figsize=(10, 5))

plt.bar(
    country_analysis.index,
    country_analysis["estimated_revenue"],
    color="teal"
)

plt.title("FinGuard AI - Country-wise Revenue")

plt.xlabel("Country")
plt.ylabel("Estimated Commission Revenue (SGD)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
method_analysis = payment_kpis(df, by="payment_method")
method_analysis["average_amount"] = df.groupby("payment_method")["amount"].mean()

print("\n===== PAYMENT METHOD ANALYSIS =====")

print(method_analysis.round(2))
plt.figure(figsize=(8, 5))

plt.bar(
    method_analysis.index,
    method_analysis["failure_rate"],
    color="coral"
)

plt.title("FinGuard AI - Payment Failure Rate")

plt.xlabel("Payment Method")
plt.ylabel("Failure Rate (%)")

plt.tight_layout()
plt.show()
# Outlier Detection using IQR

Q1 = df["amount"].quantile(0.25)

Q3 = df["amount"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR

upper_bound = Q3 + 1.5 * IQR

outliers = df[
    (df["amount"] < lower_bound) |
    (df["amount"] > upper_bound)
]

print("\n===== OUTLIER DETECTION REPORT =====")

print(f"Q1: SGD {Q1:.2f}")

print(f"Q3: SGD {Q3:.2f}")

print(f"IQR: SGD {IQR:.2f}")

print(f"Lower Bound: SGD {lower_bound:.2f}")

print(f"Upper Bound: SGD {upper_bound:.2f}")

print("Total Outliers:", len(outliers))

print("\nPotentially Unusual Transactions:")

print(outliers.head(10))
plt.figure(figsize=(10, 5))

plt.boxplot(
    df["amount"],
    patch_artist=True,
    boxprops=dict(facecolor="skyblue")
)

plt.title("FinGuard AI - Transaction Outlier Analysis")

plt.ylabel("Transaction Amount (SGD)")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.show()
outliers.to_csv(
    REPORT_DIR / "transaction_outliers.csv",
    index=False
)

print("\nOutlier Report Saved Successfully!")
# Feature Engineering

df["success_flag"] = np.where(
    df["status"] == "Success", 1, 0
)

df["failure_flag"] = np.where(
    df["status"] == "Failed", 1, 0
)

df["high_value_flag"] = np.where(
    df["amount"] >= 3000, 1, 0
)

print("\n===== FEATURE ENGINEERING =====")

print(df.head())
# Correlation Analysis

numeric_data = df[
    [
        "amount",
        "success_flag",
        "failure_flag",
        "high_value_flag"
    ]
]

correlation_matrix = numeric_data.corr()

print("\n===== CORRELATION MATRIX =====")

print(correlation_matrix.round(2))
plt.figure(figsize=(9, 6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("FinGuard AI - Correlation Analysis")

plt.tight_layout()

plt.show()
# Automated Business Insights Engine

print("\n===== AUTOMATED BUSINESS INSIGHTS =====")

best_country = country_analysis[
    "estimated_revenue"
].idxmax()

best_revenue = country_analysis[
    "estimated_revenue"
].max()

worst_method = method_analysis[
    "failure_rate"
].idxmax()

highest_failure = method_analysis[
    "failure_rate"
].max()

best_method = method_analysis[
    "success_rate"
].idxmax()

print(f"Top Revenue Market: {best_country}")

print(f"Estimated Revenue: SGD {best_revenue:,.2f}")

print(f"Best Payment Method: {best_method}")

print(f"Highest Failure Method: {worst_method}")

print(f"Highest Failure Rate: {highest_failure:.2f}%")
# Business Recommendation Engine

recommendations = []

if success_rate >= 98:
    recommendations.append(
        "Excellent payment performance. Maintain monitoring."
    )

elif success_rate >= 95:
    recommendations.append(
        "Good performance. Continue optimization."
    )

elif success_rate >= 90:
    recommendations.append(
        "Payment performance needs improvement."
    )

else:
    recommendations.append(
        "Critical payment performance. Investigate immediately."
    )

if highest_failure > 5:
    recommendations.append(
        f"Investigate payment failures in {worst_method}."
    )

if len(outliers) > 0:
    recommendations.append(
        "Review unusual transaction amounts."
    )

recommendations.append(
    f"Review growth opportunities in {best_country}."
)

print("\n===== MANAGEMENT RECOMMENDATIONS =====")

for i, recommendation in enumerate(
    recommendations, start=1
):
    print(f"{i}. {recommendation}")
# Automated Report Export System

country_analysis.to_csv(
    REPORT_DIR / "country_analysis.csv"
)

method_analysis.to_csv(
    REPORT_DIR / "payment_method_analysis.csv"
)

outliers.to_csv(
    REPORT_DIR / "outlier_report.csv",
    index=False
)

correlation_matrix.to_csv(
    REPORT_DIR / "correlation_report.csv"
)

print("\nCSV Reports Exported Successfully!")
kpi_report = pd.DataFrame({
    "Metric": [
        "Total Transactions",
        "Successful Transactions",
        "Failed Transactions",
        "Success Rate (%)",
        "Failure Rate (%)",
        "Total Transaction Value (SGD)",
        "Successful Volume (SGD)",
        "Failed Volume (SGD)",
        "Estimated Commission Revenue (SGD)"
    ],
    "Value": [
        total_transactions,
        int(kpis.successful_transactions),
        int(kpis.failed_transactions),
        success_rate,
        failure_rate,
        total_volume,
        successful_volume,
        failed_volume,
        estimated_revenue
    ]
})

with pd.ExcelWriter(
        REPORT_DIR / "FinGuard_Management_Report.xlsx",
        engine="openpyxl"
) as writer:
    pd.DataFrame({
        "Data Source": [SYNTHETIC_SOURCE],
        "KPI Definitions": [KPI_DEFINITIONS],
    }).to_excel(writer, sheet_name="Definitions", index=False)
    kpi_report.to_excel(
        writer, sheet_name="Executive Summary",
        index=False
    )

    country_analysis.to_excel(
        writer, sheet_name="Country Analysis"
    )

    method_analysis.to_excel(
        writer, sheet_name="Payment Methods"
    )

    outliers.to_excel(
        writer, sheet_name="Outliers",
        index=False
    )

    correlation_matrix.to_excel(
        writer, sheet_name="Correlation"
    )

print("Excel Management Report Generated!")
with open(
        REPORT_DIR / "business_recommendations.txt",
        "w",
        encoding="utf-8"
) as file:

    file.write("FINGUARD AI - MANAGEMENT REPORT\n")
    file.write("=" * 45 + "\n")

    file.write("Data Source: Synthetic Dataset\n")

    file.write(
        f"Total Transactions: {total_transactions:,}\n"
    )

    file.write(
        f"Success Rate: {success_rate:.2f}%\n"
    )

    file.write(
        f"Estimated Revenue: SGD {estimated_revenue:,.2f}\n"
    )

    file.write(f"Failure Rate: {failure_rate:.2f}%\n")
    file.write(f"Total Transaction Value: SGD {total_volume:,.2f}\n")
    file.write(f"{KPI_DEFINITIONS}\n")
    file.write("\nSIMULATED BUSINESS RECOMMENDATIONS\n")

    for i, recommendation in enumerate(
            recommendations, start=1
    ):
        file.write(f"{i}. {recommendation}\n")

print("Business Recommendations Exported!")

print("\n===== ALL REPORTS GENERATED =====")