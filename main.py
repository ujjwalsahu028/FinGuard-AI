import pandas as pd
import sqlite3
import matplotlib.pyplot as plt

from payment_database import SQL_REPORT_DIR, refresh_payment_database
from payment_kpis import KPI_DEFINITIONS, PROJECT_DIR, SYNTHETIC_SOURCE, payment_kpis

print("Hypothetical payment scenario using manually entered assumptions")
total_transactions = int(input("Enter total transactions: "))

successful_transactions = int(input("Enter successful transactions: "))

failed_transactions = int(input("Enter failed transactions: "))

average_transaction_value = float(input("Enter average transaction value: "))

commission_rate = float(input("Enter commission percentage: ")) / 100
if total_transactions <= 0:
    print("Error: Total transactions must be positive.")
    exit()

if successful_transactions < 0 or failed_transactions < 0:
    print("Error: Transactions cannot be negative.")
    exit()

if successful_transactions + failed_transactions != total_transactions:
    print("Error: Transaction counts do not match.")
    exit()
else:
    print("Transaction data validated successfully.")
success_rate = (successful_transactions / total_transactions) * 100
failure_rate = (failed_transactions / total_transactions) * 100
payment_volume = successful_transactions * average_transaction_value
commission_revenue = payment_volume * commission_rate
print()
print("FINGUARD AI - VERSION 0.2")
print("Daily Payment Performance Report")
print("-----------------------------------")

print("Total Transactions:", total_transactions)
print("Successful Transactions:", successful_transactions)
print("Failed Transactions:", failed_transactions)
print("Payment Success Rate:", success_rate, "%")
print("Payment Failure Rate:", failure_rate, "%")
print("Total Transaction Value (assumed): SGD", total_transactions * average_transaction_value)
print("Successful Payment Volume (assumed): SGD", payment_volume)
print("Scenario Commission Revenue (user-entered rate): SGD", commission_revenue)
print()
print("BUSINESS PERFORMANCE ANALYSIS")
print("-----------------------------------")

if success_rate >= 98:
    print("Performance: Excellent")
    print("Recommendation: Maintain current performance.")

elif success_rate >= 95:
    print("Performance: Good")
    print("Recommendation: Monitor payment failures.")

elif success_rate >= 90:
    print("Performance: Average")
    print("Recommendation: Investigate failure reasons.")

else:
    print("Performance: Critical")
    print("Recommendation: Immediate investigation required.")

print()
print("WEEKLY PAYMENT ANALYSIS")
print("-----------------------------------")

weekly_success_rates = [98, 96, 92, 89, 97, 99, 94]

for rate in weekly_success_rates:
    print("Daily Payment Success Rate:", rate, "%")

average_rate = sum(weekly_success_rates) / len(weekly_success_rates)
highest_rate = max(weekly_success_rates)
lowest_rate = min(weekly_success_rates)

print()
print("WEEKLY PERFORMANCE SUMMARY")
print("-----------------------------------")

print("Average Daily Success Rate:", round(average_rate, 2), "%")
print("Highest Success Rate:", highest_rate, "%")
print("Lowest Success Rate:", lowest_rate, "%")
critical_days = 0

for rate in weekly_success_rates:
    if rate < 90:
        critical_days += 1

print("Total Critical Days:", critical_days)
def calculate_success_rate(successful, total):
    return (successful / total) * 100


print()
print("AUTOMATED PAYMENT ANALYSIS")
print("-----------------------------------")

singapore_rate = calculate_success_rate(9800, 10000)
malaysia_rate = calculate_success_rate(9200, 10000)
indonesia_rate = calculate_success_rate(8500, 10000)

print("Singapore:", singapore_rate, "%")
print("Malaysia:", malaysia_rate, "%")
print("Indonesia:", indonesia_rate, "%")
print()
print("TRANSACTION DATASET ANALYSIS")
print("-----------------------------------")

df = pd.read_csv(PROJECT_DIR / "transactions.csv")
print(SYNTHETIC_SOURCE)
print(KPI_DEFINITIONS)

print(df)
print()
print("DATASET PERFORMANCE REPORT")
print("-----------------------------------")

kpis = payment_kpis(df).iloc[0]
total_payments = int(kpis.total_transactions)
successful_payments = int(kpis.successful_transactions)
failed_payments = int(kpis.failed_transactions)
dataset_success_rate = kpis.success_rate
dataset_failure_rate = kpis.failure_rate

print("Total Payments:", total_payments)
print("Successful Payments:", successful_payments)
print("Failed Payments:", failed_payments)
print("Success Rate:", dataset_success_rate, "%")
print("Failure Rate:", dataset_failure_rate, "%")
print()
print("FINANCIAL REVENUE ANALYSIS")
print("-----------------------------------")

successful_volume = kpis.successful_volume
failed_volume = kpis.failed_volume
estimated_revenue = kpis.estimated_revenue

print("Total Transaction Value: SGD", kpis.total_volume)
print("Successful Payment Volume: SGD", successful_volume)
print("Failed Payment Amount: SGD", failed_volume)
print("Estimated Commission Revenue: SGD", estimated_revenue)
print()
print("COUNTRY-WISE PAYMENT ANALYSIS")
print("-----------------------------------")

country_analysis = df.groupby("country")["amount"].sum()

print(country_analysis)
print()
print("COUNTRY-WISE SUCCESS RATE")
print("-----------------------------------")

country_success_rate = df.groupby("country")["status"].apply(
    lambda x: (x == "Success").mean() * 100
)

print(country_success_rate.round(2))
print()
print("PAYMENT METHOD SUCCESS RATE")
print("-----------------------------------")

method_success_rate = df.groupby("payment_method")["status"].apply(
    lambda x: (x == "Success").mean() * 100
)

print(method_success_rate.round(2))
print()
print("AUTOMATED BUSINESS RECOMMENDATIONS")
print("-----------------------------------")

for method, rate in method_success_rate.items():
    if rate < 90:
        print(method, "- Investigate payment failures.")
    else:
        print(method, "- Maintain and monitor performance.")

if total_payments < 100:
    print("Warning: Small sample size. Collect more data before making decisions.")
print()
print("SQL DATABASE INTEGRATION")
print("-----------------------------------")

SQL_REPORT_DIR.mkdir(parents=True, exist_ok=True)
database_path = SQL_REPORT_DIR / "finguard.db"
refresh_payment_database(database_path, df)
print("Constrained payment database refreshed successfully.")
print()
print("SQL TRANSACTION REPORT")
print("-----------------------------------")


conn = sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)
conn.execute("BEGIN")
query = "SELECT * FROM transactions"

sql_result = pd.read_sql_query(query, conn)

print(sql_result)

print()
print("SQL FAILED TRANSACTION ANALYSIS")
print("-----------------------------------")


query = """
SELECT *
FROM transactions
WHERE status = 'Failed'
AND amount > 200
"""

failed_report = pd.read_sql_query(query, conn)

print(failed_report)

print()
print("SQL FINANCIAL SUMMARY")
print("-----------------------------------")


query = """
SELECT
    COUNT(*) AS total_transactions,
    SUM(amount) AS total_amount,
    AVG(amount) AS average_amount,
    MIN(amount) AS minimum_amount,
    MAX(amount) AS maximum_amount
FROM transactions
"""

financial_summary = pd.read_sql_query(query, conn)

print(financial_summary.to_string(index=False))

print()
print("SQL COUNTRY-WISE FINANCIAL REPORT")
print("-----------------------------------")


query = """
SELECT
    country,
    COUNT(*) AS total_transactions,
    SUM(amount) AS total_volume,
    ROUND(AVG(amount), 2) AS average_amount
FROM transactions
GROUP BY country
ORDER BY total_volume DESC
"""

country_report = pd.read_sql_query(query, conn)

print(country_report.to_string(index=False))

print()
print("SQL COUNTRY-WISE SUCCESS RATE")
print("--------------------------------")


query = """
SELECT
    country,
    COUNT(*) AS total_transactions,
    SUM(CASE WHEN status = 'Success'
        THEN 1 ELSE 0 END) AS successful_transactions,
    ROUND(AVG(CASE WHEN status = 'Success'
        THEN 1.0 ELSE 0.0 END) * 100, 2) AS success_rate
FROM transactions
GROUP BY country
ORDER BY success_rate DESC
"""

success_report = pd.read_sql_query(query, conn)

print(success_report.to_string(index=False))

print()
print("SQL PAYMENT METHOD ANALYSIS")
print("--------------------------------")


query = """
SELECT
    payment_method,
    COUNT(*) AS total_transactions,
    SUM(CASE WHEN status = 'Success'
        THEN 1 ELSE 0 END) AS successful_transactions,
    SUM(CASE WHEN status = 'Failed'
        THEN 1 ELSE 0 END) AS failed_transactions,
    ROUND(AVG(CASE WHEN status = 'Success'
        THEN 1.0 ELSE 0.0 END) * 100, 2) AS success_rate
FROM transactions
GROUP BY payment_method
ORDER BY success_rate DESC
"""

method_report = pd.read_sql_query(query, conn)

print(method_report.to_string(index=False))

print()
print("SQL PAYMENT FAILURE AMOUNT ANALYSIS")
print("-----------------------------------")


query = """
SELECT
    payment_method,
    COUNT(*) AS failed_transactions,
    SUM(amount) AS failed_amount
FROM transactions
WHERE status = 'Failed'
GROUP BY payment_method
ORDER BY failed_amount DESC
"""

failure_report = pd.read_sql_query(query, conn)

print(failure_report.to_string(index=False))

print()
print("SQL PAYMENT METHOD ANALYSIS")
print("--------------------------------")


query = """
SELECT
    payment_method,
    COUNT(*) AS total_transactions,
    SUM(CASE WHEN status = 'Success'
        THEN 1 ELSE 0 END) AS successful_transactions,
    SUM(CASE WHEN status = 'Failed'
        THEN 1 ELSE 0 END) AS failed_transactions,
    ROUND(AVG(CASE WHEN status = 'Success'
        THEN 1.0 ELSE 0.0 END) * 100, 2) AS success_rate
FROM transactions
GROUP BY payment_method
ORDER BY success_rate DESC
"""

method_report = pd.read_sql_query(query, conn)

print(method_report.to_string(index=False))

conn.close()
print()
print("PAYMENT PERFORMANCE VISUALIZATION")

labels = ["Successful", "Failed"]

values = [successful_payments, failed_payments]

plt.pie(
    values,
    labels=labels,
    autopct="%1.1f%%",
    colors=["green", "red"]
)

plt.title("FinGuard AI - Payment Performance")

plt.show()
plt.figure(figsize=(8, 5))

plt.bar(
    success_report["country"],
    success_report["success_rate"],
    color="steelblue"
)

plt.title("FinGuard AI - Country-wise Success Rate")

plt.xlabel("Country")

plt.ylabel("Success Rate (%)")

plt.ylim(0, 100)

plt.tight_layout()

plt.show()
plt.figure(figsize=(8, 5))

plt.bar(
    method_report["payment_method"],
    method_report["success_rate"],
    color=["green", "orange", "red"]
)

plt.title("FinGuard AI - Payment Method Performance")

plt.xlabel("Payment Method")

plt.ylabel("Success Rate (%)")

plt.ylim(0, 110)

plt.tight_layout()

plt.show()
plt.figure(figsize=(8, 5))

plt.barh(
    failure_report["payment_method"],
    failure_report["failed_amount"],
    color="coral"
)

plt.title("FinGuard AI - Failed Payment Amount")

plt.xlabel("Failed Amount (SGD)")

plt.ylabel("Payment Method")

plt.tight_layout()

plt.show()
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

plt.figure(figsize=(10, 5))

plt.plot(
    days,
    weekly_success_rates,
    marker="o",
    color="blue",
    linewidth=2
)

plt.axhline(
    y=90,
    color="red",
    linestyle="--",
    label="Critical Threshold"
)

plt.title("FinGuard AI - Weekly Payment Trend")
plt.xlabel("Day")
plt.ylabel("Success Rate (%)")
plt.ylim(80, 100)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
