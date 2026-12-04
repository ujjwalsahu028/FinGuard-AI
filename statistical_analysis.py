import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from payment_kpis import PROJECT_DIR, REPORT_DIR, SYNTHETIC_SOURCE

REPORT_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(PROJECT_DIR / "transactions_cleaned.csv")
print(SYNTHETIC_SOURCE)

amount = df["amount"]

print("\n===== FINGUARD AI - STATISTICAL ANALYSIS =====")

print(f"Total Transactions: {len(df):,}")

print(f"Mean: SGD {amount.mean():,.2f}")

print(f"Median: SGD {amount.median():,.2f}")

print(f"Minimum: SGD {amount.min():,.2f}")

print(f"Maximum: SGD {amount.max():,.2f}")

print(f"Range: SGD {amount.max() - amount.min():,.2f}")

print(f"Variance: {amount.var():,.2f}")

print(f"Standard Deviation: SGD {amount.std():,.2f}")

print(f"Skewness: {amount.skew():.4f}")

print(f"Excess Kurtosis: {amount.kurt():.4f}")

print("\n===== PERCENTILE ANALYSIS =====")

for percentile in [10, 25, 50, 75, 90, 95, 99]:

    value = np.percentile(amount, percentile)

    print(f"P{percentile}: SGD {value:,.2f}")
plt.figure(figsize=(10, 6))

sns.histplot(
    amount,
    bins=40,
    kde=True,
    color="steelblue"
)

plt.axvline(
    amount.mean(),
    color="red",
    linestyle="--",
    label="Mean"
)

plt.axvline(
    amount.median(),
    color="green",
    linestyle=":",
    label="Median"
)

plt.title("FinGuard AI - Statistical Distribution")

plt.xlabel("Transaction Amount (SGD)")
plt.ylabel("Frequency")

plt.legend()
plt.tight_layout()
plt.show()
print("\n===== STANDARD ERROR ANALYSIS =====")

sample_size = len(amount)

sample_mean = amount.mean()

sample_std = amount.std()

standard_error = sample_std / np.sqrt(sample_size)

print(f"Sample Size: {sample_size:,}")

print(f"Sample Mean: SGD {sample_mean:,.2f}")

print(f"Standard Deviation: {sample_std:,.2f}")

print(f"Standard Error: {standard_error:.4f}")
print("\n===== 95% CONFIDENCE INTERVAL =====")

confidence_level = 0.95

lower_bound, upper_bound = stats.t.interval(
    confidence_level,
    df=sample_size - 1,
    loc=sample_mean,
    scale=standard_error
)

margin_of_error = upper_bound - sample_mean

print(f"Confidence Level: {confidence_level * 100}%")

print(f"Lower Bound: SGD {lower_bound:,.2f}")

print(f"Upper Bound: SGD {upper_bound:,.2f}")

print(f"Margin of Error: SGD {margin_of_error:,.2f}")
from statsmodels.stats.proportion import proportion_confint

print("\n===== PAYMENT SUCCESS CONFIDENCE INTERVAL =====")

total_transactions = len(df)

successful_transactions = (
        df["status"] == "Success"
).sum()

success_rate = (
        successful_transactions / total_transactions
)

success_lower, success_upper = proportion_confint(
    count=successful_transactions,
    nobs=total_transactions,
    alpha=0.05,
    method="wilson"
)

print(f"Success Rate: {success_rate * 100:.2f}%")

print(f"Lower Bound: {success_lower * 100:.2f}%")

print(f"Upper Bound: {success_upper * 100:.2f}%")
print("\n===== COUNTRY CONFIDENCE INTERVAL =====")

country_results = []

for country, group in df.groupby("country"):
    total = len(group)

    successful = (
            group["status"] == "Success"
    ).sum()

    rate = successful / total

    lower, upper = proportion_confint(
        count=successful,
        nobs=total,
        alpha=0.05,
        method="wilson"
    )

    country_results.append({
        "country": country,
        "total_transactions": total,
        "success_rate": round(rate * 100, 2),
        "lower_bound": round(lower * 100, 2),
        "upper_bound": round(upper * 100, 2)
    })

confidence_report = pd.DataFrame(country_results).assign(data_source=SYNTHETIC_SOURCE)

print(confidence_report.to_string(index=False))
plt.figure(figsize=(10, 6))

rates = confidence_report["success_rate"]

lower_errors = rates - confidence_report["lower_bound"]

upper_errors = confidence_report["upper_bound"] - rates

plt.errorbar(
    confidence_report["country"],
    rates,
    yerr=[lower_errors, upper_errors],
    fmt="o",
    capsize=6,
    color="teal"
)

plt.title("FinGuard AI - 95% Confidence Intervals")

plt.xlabel("Country")

plt.ylabel("Payment Success Rate (%)")

plt.xticks(rotation=30)

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "country_confidence_intervals.png",
    dpi=300
)

plt.show()
confidence_report.to_csv(
    REPORT_DIR / "country_confidence_report.csv",
    index=False
)

print("\nConfidence Interval Analysis Completed!")
print("\n===== HYPOTHESIS TESTING =====")

hypothesized_mean = 2500

alpha = 0.05

t_statistic, p_value = stats.ttest_1samp(
    amount,
    popmean=hypothesized_mean
)

print(f"Hypothesized Mean: SGD {hypothesized_mean}")

print(f"Actual Sample Mean: SGD {amount.mean():,.2f}")

print(f"T-Statistic: {t_statistic:.4f}")

print(f"P-Value: {p_value:.6f}")

print(f"Significance Level: {alpha}")

if p_value < alpha:

    decision = "Reject Null Hypothesis"

    print(decision)

    print("Statistically significant difference detected.")

else:

    decision = "Fail to Reject Null Hypothesis"

    print(decision)

    print("Insufficient evidence of a significant difference.")
print("\n===== SINGAPORE VS MALAYSIA =====")

singapore_amount = df[
    df["country"] == "Singapore"
    ]["amount"]

malaysia_amount = df[
    df["country"] == "Malaysia"
    ]["amount"]

country_t, country_p = stats.ttest_ind(
    singapore_amount,
    malaysia_amount,
    equal_var=False
)

print(f"Singapore Mean: SGD {singapore_amount.mean():,.2f}")

print(f"Malaysia Mean: SGD {malaysia_amount.mean():,.2f}")

print(f"T-Statistic: {country_t:.4f}")

print(f"P-Value: {country_p:.6f}")

if country_p < alpha:

    country_decision = "Reject Null Hypothesis"

    print("Significant difference between markets.")

else:

    country_decision = "Fail to Reject Null Hypothesis"

    print("Insufficient evidence of a difference.")
hypothesis_report = pd.DataFrame({

    "test": [
        "One Sample T-Test",
        "Welch Two Sample T-Test"
    ],

    "business_objective": [
        "Average Amount vs SGD 2500",
        "Singapore vs Malaysia"
    ],

    "t_statistic": [
        t_statistic,
        country_t
    ],

    "p_value": [
        p_value,
        country_p
    ],

    "significance_level": [
        alpha,
        alpha
    ],

    "decision": [
        decision,
        country_decision
    ]
})

hypothesis_report["data_source"] = SYNTHETIC_SOURCE
hypothesis_report.to_csv(
    REPORT_DIR / "hypothesis_testing_report.csv",
    index=False
)

print("\nHypothesis Testing Report Exported!")

print(hypothesis_report.to_string(index=False))
print("\n===== CHI-SQUARE TEST =====")

contingency_table = pd.crosstab(
    df["payment_method"],
    df["status"]
)

print("\nObserved Frequency Table:")

print(contingency_table)
chi2, chi_p_value, dof, expected = (
    stats.chi2_contingency(contingency_table)
)

print(f"\nChi-Square Statistic: {chi2:.4f}")

print(f"P-Value: {chi_p_value:.6f}")

print(f"Degrees of Freedom: {dof}")

print("\nExpected Frequency Table:")

expected_table = pd.DataFrame(
    expected,
    index=contingency_table.index,
    columns=contingency_table.columns
)

print(expected_table.round(2))

if chi_p_value < alpha:

    chi_decision = "Reject Null Hypothesis"

    print("\nSignificant association detected.")

else:

    chi_decision = "Fail to Reject Null Hypothesis"

    print("\nInsufficient evidence of an association.")

print(chi_decision)

if (expected < 5).any():
    print("Warning: Small expected cell counts.")
print("\n===== EFFECT SIZE ANALYSIS =====")

n = contingency_table.to_numpy().sum()

rows, columns = contingency_table.shape

cramers_v = np.sqrt(
    chi2 / (n * min(rows - 1, columns - 1))
)

print(f"Cramer's V: {cramers_v:.4f}")

if cramers_v < 0.1:

    effect_size = "Very Weak Association"

elif cramers_v < 0.3:

    effect_size = "Weak Association"

elif cramers_v < 0.5:

    effect_size = "Moderate Association"

else:

    effect_size = "Strong Association"

print(effect_size)
failure_rates = (
                        contingency_table["Failed"]
                        / contingency_table.sum(axis=1)
                ) * 100

plt.figure(figsize=(9, 5))

failure_rates.plot(
    kind="bar",
    color="steelblue"
)

plt.title("FinGuard AI - Payment Failure Analysis")

plt.xlabel("Payment Method")

plt.ylabel("Failure Rate (%)")

plt.xticks(rotation=0)

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "chi_square_payment_analysis.png",
    dpi=300
)

plt.show()
print("\n===== BUSINESS RECOMMENDATIONS =====")

highest_failure_method = failure_rates.idxmax()

highest_failure_rate = failure_rates.max()

print("Highest Failure Method:", highest_failure_method)

print(f"Failure Rate: {highest_failure_rate:.2f}%")

if chi_p_value < alpha:

    recommendation = (
        "Investigate payment method performance "
        "and potential technical issues."
    )

else:

    recommendation = (
        "Continue monitoring. Insufficient evidence "
        "of payment method association."
    )

print(recommendation)
chi_square_report = pd.DataFrame([{

    "test": "Chi-Square Test of Independence",

    "chi_square_statistic": chi2,

    "p_value": chi_p_value,

    "degrees_of_freedom": dof,

    "cramers_v": cramers_v,

    "effect_size": effect_size,

    "decision": chi_decision,

    "recommendation": recommendation

}])

chi_square_report["data_source"] = SYNTHETIC_SOURCE
chi_square_report.to_csv(
    REPORT_DIR / "chi_square_report.csv",
    index=False
)

contingency_table.to_csv(
    REPORT_DIR / "observed_frequency.csv"
)

expected_table.to_csv(
    REPORT_DIR / "expected_frequency.csv"
)

print("\nChi-Square Analysis Completed Successfully!")