import pandas as pd
import sqlite3

from payment_database import SQL_REPORT_DIR, refresh_payment_database
from payment_kpis import KPI_DEFINITIONS, PROJECT_DIR, SYNTHETIC_SOURCE


df = pd.read_csv(PROJECT_DIR / "transactions_cleaned.csv")
SQL_REPORT_DIR.mkdir(parents=True, exist_ok=True)
database_path = SQL_REPORT_DIR / "finguard_advanced.db"
print(SYNTHETIC_SOURCE)
print(KPI_DEFINITIONS)

refresh_payment_database(database_path, df)
print("Constrained payment database refreshed successfully.")

conn = sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)
conn.execute("BEGIN")  # Use one committed snapshot for every SQL report.
query = """
SELECT name
FROM sqlite_master
WHERE type = 'table'
"""

tables = pd.read_sql_query(query, conn)

print("\n===== DATABASE TABLES =====")

print(tables.to_string(index=False))

query = """
SELECT
    t.transaction_id,
    t.country,
    t.amount,
    t.status,
    t.payment_method,
    p.commission_rate

FROM transactions AS t

INNER JOIN payment_methods AS p
    ON t.payment_method = p.payment_method

LIMIT 10
"""

joined_report = pd.read_sql_query(query, conn)

print("\n===== INNER JOIN REPORT =====")

print(joined_report.to_string(index=False))
query = """
SELECT
    t.payment_method,

    COUNT(*) AS total_transactions,

    ROUND(SUM(t.amount), 2)
        AS successful_volume,

    p.commission_rate * 100
        AS commission_percentage,

    ROUND(
        SUM(t.amount * p.commission_rate), 2
    ) AS estimated_revenue

FROM transactions AS t

INNER JOIN payment_methods AS p
    ON t.payment_method = p.payment_method

WHERE t.status = 'Success'

GROUP BY
    t.payment_method,
    p.commission_rate

ORDER BY estimated_revenue DESC
"""

revenue_report = pd.read_sql_query(query, conn)

print("\n===== DYNAMIC REVENUE REPORT =====")

print(revenue_report.to_string(index=False))

query = """
SELECT
    t.transaction_id,
    t.country,
    t.amount,
    t.payment_method,
    p.commission_rate

FROM transactions AS t

LEFT JOIN payment_methods AS p
    ON t.payment_method = p.payment_method

LIMIT 10
"""

left_join_report = pd.read_sql_query(query, conn)

print("\n===== LEFT JOIN REPORT =====")

print(left_join_report.to_string(index=False))
query = """
SELECT
    t.transaction_id,
    t.payment_method,
    t.amount

FROM transactions AS t

LEFT JOIN payment_methods AS p
    ON t.payment_method = p.payment_method

WHERE p.payment_method IS NULL
"""

unmatched_records = pd.read_sql_query(query, conn)

print("\n===== DATA INTEGRITY REPORT =====")

print("Unmatched Records:", len(unmatched_records))

print(unmatched_records)
query = """
SELECT
    t.transaction_id,
    t.country,
    c.region,
    c.currency AS local_currency,
    t.amount AS amount_sgd,
    t.status,
    t.payment_method,
    p.commission_rate,

    CASE
        WHEN t.status = 'Success'
        THEN t.amount * p.commission_rate
        ELSE 0
    END AS estimated_revenue_sgd

FROM transactions AS t

INNER JOIN countries AS c
    ON t.country = c.country

INNER JOIN payment_methods AS p
    ON t.payment_method = p.payment_method
"""

master_report = pd.read_sql_query(query, conn)

print("\n===== MASTER TRANSACTION REPORT =====")

print(master_report.head(10).to_string(index=False))

print("\nTotal Records:", len(master_report))

master_report.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "master_transaction_report.csv",
    index=False
)

print("Master Report Exported Successfully!")

query = """
SELECT
    transaction_id,
    country,
    amount,
    payment_method,
    status,

    CASE
        WHEN amount >= 4000 THEN 'High Value'
        WHEN amount >= 1500 THEN 'Medium Value'
        ELSE 'Low Value'
    END AS transaction_category

FROM transactions
"""

risk_report = pd.read_sql_query(query, conn)

print("\n===== TRANSACTION CLASSIFICATION =====")

print(risk_report.head(10).to_string(index=False))
query = """
SELECT

    CASE
        WHEN amount >= 4000 THEN 'High Value'
        WHEN amount >= 1500 THEN 'Medium Value'
        ELSE 'Low Value'
    END AS transaction_category,

    COUNT(*) AS total_transactions,

    ROUND(SUM(amount), 2) AS total_volume,

    SUM(
        CASE
            WHEN status = 'Failed' THEN 1
            ELSE 0
        END
    ) AS failed_transactions,

    ROUND(
        AVG(
            CASE
                WHEN status = 'Failed' THEN 1.0
                ELSE 0.0
            END
        ) * 100, 2
    ) AS failure_rate

FROM transactions

GROUP BY transaction_category

ORDER BY total_volume DESC
"""

category_report = pd.read_sql_query(query, conn)

print("\n===== CATEGORY PERFORMANCE REPORT =====")

print(category_report.to_string(index=False))

category_report.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "transaction_category_report.csv",
    index=False
)
query = """
SELECT
    transaction_id,
    country,
    amount,
    payment_method,
    status

FROM transactions

WHERE amount > (
    SELECT AVG(amount)
    FROM transactions
)

ORDER BY amount DESC
"""

above_average_report = pd.read_sql_query(query, conn)

print("\n===== ABOVE-AVERAGE TRANSACTIONS =====")

print(above_average_report.head(10).to_string(index=False))

print("Total Above-Average Transactions:",
      len(above_average_report))
query = """
SELECT
    country,

    COUNT(*) AS total_transactions,

    ROUND(
        AVG(
            CASE
                WHEN status = 'Failed' THEN 1.0
                ELSE 0.0
            END
        ) * 100, 2
    ) AS failure_rate

FROM transactions

GROUP BY country

HAVING AVG(
    CASE
        WHEN status = 'Failed' THEN 1.0
        ELSE 0.0
    END
) > (
    SELECT AVG(
        CASE
            WHEN status = 'Failed' THEN 1.0
            ELSE 0.0
        END
    )
    FROM transactions
)

ORDER BY failure_rate DESC
"""

country_failure_report = pd.read_sql_query(query, conn)

print("\n===== ABOVE-AVERAGE FAILURE MARKETS =====")

print(country_failure_report.to_string(index=False))
above_average_report.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "above_average_transactions.csv",
    index=False
)

country_failure_report.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "country_failure_report.csv",
    index=False
)

print("\nSubquery Reports Exported Successfully!")

query = """
WITH country_performance AS (

    SELECT
        country,
        COUNT(*) AS total_transactions,

        SUM(
            CASE
                WHEN status = 'Success' THEN 1
                ELSE 0
            END
        ) AS successful_transactions,

        SUM(amount) AS total_volume

    FROM transactions

    GROUP BY country
)

SELECT
    country,
    total_transactions,
    successful_transactions,

    ROUND(
        successful_transactions * 100.0
        / total_transactions, 2
    ) AS success_rate,

    ROUND(total_volume, 2) AS total_volume

FROM country_performance

ORDER BY success_rate DESC
"""

cte_report = pd.read_sql_query(query, conn)

print("\n===== CTE COUNTRY PERFORMANCE =====")

print(cte_report.to_string(index=False))
query = """
WITH successful_payments AS (

    SELECT
        t.country,
        t.amount,
        p.commission_rate

    FROM transactions AS t

    INNER JOIN payment_methods AS p
        ON t.payment_method = p.payment_method

    WHERE t.status = 'Success'
),

country_revenue AS (

    SELECT
        country,

        COUNT(*) AS successful_transactions,

        SUM(amount) AS successful_volume,

        SUM(amount * commission_rate)
            AS estimated_revenue

    FROM successful_payments

    GROUP BY country
)

SELECT
    country,
    successful_transactions,

    ROUND(successful_volume, 2)
        AS successful_volume,

    ROUND(estimated_revenue, 2)
        AS estimated_revenue

FROM country_revenue

ORDER BY estimated_revenue DESC
"""

cte_revenue_report = pd.read_sql_query(query, conn)

print("\n===== ADVANCED CTE REVENUE REPORT =====")

print(cte_revenue_report.to_string(index=False))
cte_report.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "cte_country_performance.csv",
    index=False
)

cte_revenue_report.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "cte_revenue_report.csv",
    index=False
)

print("\nCTE Reports Exported Successfully!")

query = """
SELECT
    transaction_id,
    country,
    amount,
    payment_method,

    ROW_NUMBER() OVER (
        PARTITION BY country
        ORDER BY amount DESC, transaction_id
    ) AS transaction_rank

FROM transactions

ORDER BY country, transaction_rank
"""

window_report = pd.read_sql_query(query, conn)

print("\n===== COUNTRY TRANSACTION RANKING =====")

print(window_report.head(15).to_string(index=False))
query = """
SELECT
    transaction_id,
    country,
    amount,

    ROUND(
        AVG(amount) OVER (
            PARTITION BY country
        ), 2
    ) AS country_average,

    ROUND(
        amount - AVG(amount) OVER (
            PARTITION BY country
        ), 2
    ) AS difference_from_average

FROM transactions
"""

average_comparison = pd.read_sql_query(query, conn)

print("\n===== COUNTRY AVERAGE COMPARISON =====")

print(average_comparison.head(10).to_string(index=False))
query = """
SELECT
    transaction_id,
    country,
    amount,

    ROUND(
        SUM(amount) OVER (
            ORDER BY transaction_id
            ROWS BETWEEN UNBOUNDED PRECEDING
            AND CURRENT ROW
        ), 2
    ) AS running_total

FROM transactions

WHERE status = 'Success'

ORDER BY transaction_id
"""

running_total_report = pd.read_sql_query(query, conn)

print("\n===== RUNNING TOTAL REPORT =====")

print(running_total_report.head(10).to_string(index=False))
window_report.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "transaction_ranking.csv",
    index=False
)

average_comparison.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "average_comparison.csv",
    index=False
)

running_total_report.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "running_total_report.csv",
    index=False
)

print("\nWindow Function Reports Exported!")

query = """
SELECT
    transaction_id,
    country,
    amount,

    ROW_NUMBER() OVER (
        PARTITION BY country
        ORDER BY amount DESC, transaction_id
    ) AS row_number,

    RANK() OVER (
        PARTITION BY country
        ORDER BY amount DESC
    ) AS transaction_rank,

    DENSE_RANK() OVER (
        PARTITION BY country
        ORDER BY amount DESC
    ) AS dense_rank

FROM transactions

ORDER BY country, row_number
"""

ranking_report = pd.read_sql_query(query, conn)

print("\n===== ADVANCED RANKING REPORT =====")

print(ranking_report.head(20).to_string(index=False))
query = """
WITH ranked_transactions AS (

    SELECT
        transaction_id,
        country,
        amount,
        payment_method,
        status,

        ROW_NUMBER() OVER (
            PARTITION BY country
            ORDER BY amount DESC, transaction_id
        ) AS transaction_rank

    FROM transactions
)

SELECT *

FROM ranked_transactions

WHERE transaction_rank <= 5

ORDER BY country, transaction_rank
"""

top_transactions = pd.read_sql_query(query, conn)

print("\n===== TOP 5 TRANSACTIONS PER COUNTRY =====")

print(top_transactions.to_string(index=False))

print("\nTotal Records:", len(top_transactions))
ranking_report.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "advanced_ranking_report.csv",
    index=False
)

top_transactions.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "top_5_transactions_per_country.csv",
    index=False
)

print("\nRanking Reports Exported Successfully!")

query = """
WITH country_revenue AS (

    SELECT
        t.country,

        SUM(t.amount * p.commission_rate)
            AS estimated_revenue

    FROM transactions AS t

    INNER JOIN payment_methods AS p
        ON t.payment_method = p.payment_method

    WHERE t.status = 'Success'

    GROUP BY t.country
)

SELECT
    country,

    ROUND(estimated_revenue, 2)
        AS estimated_revenue,

    ROUND(
        estimated_revenue * 100.0 /
        SUM(estimated_revenue) OVER (), 2
    ) AS revenue_contribution,

    ROUND(
        SUM(estimated_revenue) OVER (
            ORDER BY estimated_revenue DESC, country
            ROWS BETWEEN UNBOUNDED PRECEDING
            AND CURRENT ROW
        ) * 100.0 /
        SUM(estimated_revenue) OVER (), 2
    ) AS cumulative_contribution

FROM country_revenue

ORDER BY estimated_revenue DESC, country
"""

pareto_report = pd.read_sql_query(query, conn)

print("\n===== REVENUE CONTRIBUTION REPORT =====")

print(pareto_report.to_string(index=False))
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.bar(
    pareto_report["country"],
    pareto_report["revenue_contribution"],
    color="teal",
    label="Revenue Contribution"
)

plt.plot(
    pareto_report["country"],
    pareto_report["cumulative_contribution"],
    color="orange",
    marker="o",
    linewidth=2,
    label="Cumulative Contribution"
)

plt.axhline(
    y=80,
    color="red",
    linestyle="--",
    label="80% Threshold"
)

plt.title("FinGuard AI - Revenue Pareto Analysis")

plt.xlabel("Country")
plt.ylabel("Revenue Contribution (%)")

plt.ylim(0, 110)
plt.xticks(rotation=30)
plt.legend()
plt.tight_layout()

plt.savefig(
    SQL_REPORT_DIR / "revenue_pareto_chart.png",
    dpi=300
)

plt.show()
# Identify markets contributing to at least 80% revenue

priority_count = (
    pareto_report["cumulative_contribution"] < 80
).sum() + 1

priority_markets = pareto_report.head(priority_count)

print("\n===== PRIORITY REVENUE MARKETS =====")

print(priority_markets.to_string(index=False))

pareto_report.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "revenue_contribution_report.csv",
    index=False
)

priority_markets.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "priority_markets.csv",
    index=False
)

print("\nPareto Analysis Completed Successfully!")

query = """
WITH country_kpis AS (

    SELECT
        t.country,

        COUNT(*) AS total_transactions,

        SUM(
            CASE WHEN t.status = 'Success'
            THEN 1 ELSE 0 END
        ) AS successful_transactions,

        SUM(
            CASE WHEN t.status = 'Failed'
            THEN 1 ELSE 0 END
        ) AS failed_transactions,

        AVG(
            CASE WHEN t.status = 'Success'
            THEN 1.0 ELSE 0.0 END
        ) * 100 AS success_rate,

        SUM(t.amount) AS total_volume,

        SUM(
            CASE WHEN t.status = 'Success'
            THEN t.amount * p.commission_rate
            ELSE 0 END
        ) AS estimated_revenue

    FROM transactions AS t

    LEFT JOIN payment_methods AS p
        ON t.payment_method = p.payment_method

    GROUP BY t.country
)

SELECT
    country,
    total_transactions,
    successful_transactions,
    failed_transactions,

    ROUND(success_rate, 2) AS success_rate,

    ROUND(failed_transactions * 100.0 / total_transactions, 2)
        AS failure_rate,

    ROUND(total_volume, 2) AS total_volume,

    ROUND(estimated_revenue, 2)
        AS estimated_revenue,

    DENSE_RANK() OVER (
        ORDER BY estimated_revenue DESC
    ) AS revenue_rank,

    CASE
        WHEN success_rate >= 98 THEN 'Excellent'
        WHEN success_rate >= 95 THEN 'Good'
        WHEN success_rate >= 90 THEN 'Average'
        ELSE 'Critical'
    END AS performance_status

FROM country_kpis

ORDER BY revenue_rank
"""

executive_report = pd.read_sql_query(query, conn)

print("\n===== EXECUTIVE BUSINESS REPORT =====")

print(executive_report.to_string(index=False))
print("\n===== EXECUTIVE SUMMARY =====")

top_market = executive_report.iloc[0]

lowest_performance = executive_report.loc[
    executive_report["success_rate"].idxmin()
]

print("Top Revenue Market:", top_market["country"])

print(
    "Estimated Revenue: SGD",
    round(top_market["estimated_revenue"], 2)
)

print(
    "Market Requiring Review:",
    lowest_performance["country"]
)

print(
    "Success Rate:",
    lowest_performance["success_rate"],
    "%"
)

print(
    "Total Estimated Revenue: SGD",
    round(pd.read_sql_query("""
        SELECT SUM(t.amount * p.commission_rate) AS revenue
        FROM transactions AS t
        JOIN payment_methods AS p ON t.payment_method = p.payment_method
        WHERE t.status = 'Success'
        """, conn).at[0, "revenue"], 2)
)
executive_report.assign(data_source=SYNTHETIC_SOURCE).to_csv(
    SQL_REPORT_DIR / "executive_business_report.csv",
    index=False
)

executive_report.assign(data_source=SYNTHETIC_SOURCE).to_excel(
    SQL_REPORT_DIR / "FinGuard_Executive_Report.xlsx",
    index=False
)

conn.close()

print("\nExecutive Reports Generated Successfully!")

print("\nADVANCED SQL MODULE COMPLETED!")
