import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from payment_kpis import REPORT_DIR

from statsmodels.stats.proportion import (
    proportions_ztest,
    proportion_confint
)

SIMULATION_SOURCE = "Simulated A/B experiment"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
print(SIMULATION_SOURCE)
rng = np.random.default_rng(42)

sample_size = 5000

control = pd.DataFrame({

    "group": "A",

    "payment_system": "Existing",

    "success": rng.binomial(
        1, 0.92, sample_size
    )
})

treatment = pd.DataFrame({

    "group": "B",

    "payment_system": "New",

    "success": rng.binomial(
        1, 0.95, sample_size
    )
})

experiment = pd.concat(
    [control, treatment],
    ignore_index=True
)

experiment["transaction_id"] = np.arange(
    1, len(experiment) + 1
)

experiment["status"] = np.where(
    experiment["success"] == 1,
    "Success",
    "Failed"
)

experiment.to_csv(
    REPORT_DIR / "ab_testing_dataset.csv",
    index=False
)

print("\n===== FINGUARD AI - A/B TESTING =====")

print(experiment.head(10))

print("\nTotal Transactions:", len(experiment))
experiment_summary = experiment.groupby(
    ["group", "payment_system"]
).agg(

    total_transactions=("success", "count"),

    successful_transactions=("success", "sum")

).reset_index()

experiment_summary["failed_transactions"] = (

    experiment_summary["total_transactions"]

    - experiment_summary["successful_transactions"]
)

experiment_summary["success_rate"] = (

    experiment_summary["successful_transactions"]

    / experiment_summary["total_transactions"]

) * 100

experiment_summary["failure_rate"] = (

    100 * experiment_summary["failed_transactions"]
    / experiment_summary["total_transactions"]
)

print("\n===== EXPERIMENT PERFORMANCE =====")

print(
    experiment_summary.round(2).to_string(index=False)
)
control_rate = control["success"].mean()

treatment_rate = treatment["success"].mean()

absolute_uplift = (
    treatment_rate - control_rate
) * 100

relative_uplift = (

    (treatment_rate - control_rate)

    / control_rate

) * 100

failure_reduction = (

    ((1 - control_rate) - (1 - treatment_rate))

    / (1 - control_rate)

) * 100

print("\n===== EXPERIMENT UPLIFT =====")

print(f"Control Success Rate: {control_rate * 100:.2f}%")

print(f"Treatment Success Rate: {treatment_rate * 100:.2f}%")

print(f"Absolute Uplift: {absolute_uplift:.2f} percentage points")

print(f"Relative Uplift: {relative_uplift:.2f}%")

print(f"Relative Failure Reduction: {failure_reduction:.2f}%")
plt.figure(figsize=(8, 5))

bars = plt.bar(

    ["Existing System", "New System"],

    [control_rate * 100, treatment_rate * 100],

    color=["steelblue", "seagreen"]
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

plt.title("FinGuard AI - Simulated A/B Testing Performance")

plt.ylabel("Payment Success Rate (%)")

plt.ylim(0, 105)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "ab_testing_comparison.png",
    dpi=300
)

plt.show()
experiment_summary["data_source"] = SIMULATION_SOURCE
experiment_summary.to_csv(

    REPORT_DIR / "ab_testing_summary.csv",

    index=False
)

print("\nA/B Testing Dataset Generated!")

print("Experiment Performance Analysis Completed!")
print("\n===== TWO-PROPORTION Z-TEST =====")

alpha = 0.05

control_success = control["success"].sum()

treatment_success = treatment["success"].sum()

success_counts = np.array([
    treatment_success,
    control_success
])

sample_counts = np.array([
    len(treatment),
    len(control)
])

z_statistic, p_value = proportions_ztest(
    success_counts,
    sample_counts,
    alternative="two-sided"
)

print(f"Control Successes: {control_success}")

print(f"Treatment Successes: {treatment_success}")

print(f"Z-Statistic: {z_statistic:.4f}")

print(f"P-Value: {p_value:.10f}")

if p_value < alpha:

    decision = "Reject Null Hypothesis"

    print("Statistically significant difference detected.")

else:

    decision = "Fail to Reject Null Hypothesis"

    print("Insufficient evidence of a difference.")

print(decision)
from statsmodels.stats.proportion import (
    confint_proportions_2indep
)

print("\n===== UPLIFT CONFIDENCE INTERVAL =====")

uplift_lower, uplift_upper = (
    confint_proportions_2indep(

        count1=treatment_success,

        nobs1=len(treatment),

        count2=control_success,

        nobs2=len(control),

        method="newcomb",

        compare="diff",

        alpha=0.05
    )
)

print(f"Observed Uplift: {absolute_uplift:.2f} pp")

print(f"Lower Bound: {uplift_lower * 100:.2f} pp")

print(f"Upper Bound: {uplift_upper * 100:.2f} pp")
plt.figure(figsize=(9, 4))

plt.errorbar(

    absolute_uplift,

    0,

    xerr=[

        [absolute_uplift - uplift_lower * 100],

        [uplift_upper * 100 - absolute_uplift]

    ],

    fmt="o",

    capsize=8,

    color="teal",

    markersize=9
)

plt.axvline(
    x=0,
    color="red",
    linestyle="--",
    label="No Improvement"
)

plt.title("FinGuard AI - Simulated Treatment Effect")

plt.xlabel("Success Rate Improvement (Percentage Points)")

plt.yticks([])

plt.legend()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "ab_uplift_confidence_interval.png",
    dpi=300
)

plt.show()
print("\n===== EXPERIMENT DECISION ENGINE =====")

minimum_business_uplift = 1.0

if p_value < alpha:

    if uplift_lower * 100 >= minimum_business_uplift:

        experiment_decision = (
            "Recommend Controlled Rollout"
        )

    elif absolute_uplift > 0:

        experiment_decision = (
            "Positive Effect - Further Validation Required"
        )

    else:

        experiment_decision = (
            "Reject New Payment System"
        )

else:

    experiment_decision = (
        "Inconclusive - Review Experiment Design"
    )

print("Final Decision:", experiment_decision)
ab_statistical_report = pd.DataFrame([{

    "control_sample_size": len(control),

    "treatment_sample_size": len(treatment),

    "control_success_rate": control_rate * 100,

    "treatment_success_rate": treatment_rate * 100,

    "absolute_uplift_pp": absolute_uplift,

    "relative_uplift_percent": relative_uplift,

    "z_statistic": z_statistic,

    "p_value": p_value,

    "confidence_lower_pp": uplift_lower * 100,

    "confidence_upper_pp": uplift_upper * 100,

    "statistical_decision": decision,

    "business_decision": experiment_decision

}])

ab_statistical_report["data_source"] = SIMULATION_SOURCE
ab_statistical_report.to_csv(

    REPORT_DIR / "ab_statistical_report.csv",

    index=False
)

print("\nA/B Statistical Evaluation Completed!")
print("\n===== BUSINESS IMPACT ANALYSIS =====")

monthly_transactions = 100000

average_transaction_value = 250

commission_rate = 0.02

implementation_cost = 10000

monthly_operating_cost = 1000

additional_successful_payments = (
    monthly_transactions
    * (treatment_rate - control_rate)
)

incremental_payment_volume = (
    additional_successful_payments
    * average_transaction_value
)

incremental_revenue = (
    incremental_payment_volume
    * commission_rate
)

monthly_net_benefit = (
    incremental_revenue
    - monthly_operating_cost
)

print(
    f"Additional Successful Payments: "
    f"{additional_successful_payments:,.0f}"
)

print(
    f"Incremental Payment Volume: "
    f"SGD {incremental_payment_volume:,.2f}"
)

print(
    f"Incremental Monthly Revenue: "
    f"SGD {incremental_revenue:,.2f}"
)

print(
    f"Monthly Net Benefit: "
    f"SGD {monthly_net_benefit:,.2f}"
)
print("\n===== ROI ANALYSIS =====")

annual_revenue = incremental_revenue * 12

annual_total_cost = (
    implementation_cost
    + monthly_operating_cost * 12
)

annual_net_profit = (
    annual_revenue - annual_total_cost
)

roi = (
    annual_net_profit / annual_total_cost
) * 100

print(f"Annual Incremental Revenue: SGD {annual_revenue:,.2f}")

print(f"Annual Total Cost: SGD {annual_total_cost:,.2f}")

print(f"Annual Net Benefit: SGD {annual_net_profit:,.2f}")

print(f"First-Year ROI: {roi:.2f}%")

if monthly_net_benefit > 0:

    payback_period = (
        implementation_cost / monthly_net_benefit
    )

    print(f"Payback Period: {payback_period:.2f} months")

else:

    payback_period = np.nan

    print("No positive payback under current assumptions.")
from statsmodels.stats.power import NormalIndPower

from statsmodels.stats.proportion import proportion_effectsize

print("\n===== STATISTICAL POWER ANALYSIS =====")

baseline_rate = 0.92

expected_rate = 0.95

desired_power = 0.80

alpha = 0.05

statistical_effect_size = abs(
    proportion_effectsize(
        expected_rate,
        baseline_rate
    )
)

power_analysis = NormalIndPower()

required_sample_size = power_analysis.solve_power(

    effect_size=statistical_effect_size,

    power=desired_power,

    alpha=alpha,

    ratio=1.0,

    alternative="two-sided"
)

required_sample_size = int(
    np.ceil(required_sample_size)
)

design_power = power_analysis.power(

    effect_size=statistical_effect_size,

    nobs1=len(control),

    alpha=alpha,

    ratio=len(treatment) / len(control),

    alternative="two-sided"
)

print(f"Effect Size: {statistical_effect_size:.4f}")

print(f"Desired Power: {desired_power * 100:.0f}%")

print(f"Required Sample Per Group: {required_sample_size:,}")

print(f"Total Required Sample: {required_sample_size * 2:,}")

print(f"Design Power: {design_power * 100:.2f}%")
print("\n===== REVENUE SCENARIO ANALYSIS =====")

conservative_revenue = (
        monthly_transactions
        * uplift_lower
        * average_transaction_value
        * commission_rate
)

optimistic_revenue = (
        monthly_transactions
        * uplift_upper
        * average_transaction_value
        * commission_rate
)

scenario_report = pd.DataFrame({

    "scenario": [
        "Conservative",
        "Base Case",
        "Optimistic"
    ],

    "monthly_incremental_revenue": [

        conservative_revenue,

        incremental_revenue,

        optimistic_revenue
    ]
})

print(
    scenario_report.round(2).to_string(index=False)
)
business_impact_report = pd.DataFrame({

    "metric": [

        "Monthly Transactions",
        "Additional Successful Payments",
        "Incremental Payment Volume",
        "Monthly Incremental Revenue",
        "Monthly Operating Cost",
        "Monthly Net Benefit",
        "Implementation Cost",
        "Annual Net Benefit",
        "First-Year ROI (%)",
        "Payback Period (Months)",
        "Required Sample Per Group",
        "Design Power (%)"
    ],

    "value": [

        monthly_transactions,
        additional_successful_payments,
        incremental_payment_volume,
        incremental_revenue,
        monthly_operating_cost,
        monthly_net_benefit,
        implementation_cost,
        annual_net_profit,
        roi,
        payback_period,
        required_sample_size,
        design_power * 100
    ]
})

business_impact_report["data_source"] = SIMULATION_SOURCE
scenario_report["data_source"] = SIMULATION_SOURCE

with pd.ExcelWriter(

        REPORT_DIR / "FinGuard_AB_Testing_Report.xlsx",

        engine="openpyxl"

) as writer:

    experiment_summary.to_excel(
        writer,
        sheet_name="Experiment Summary",
        index=False
    )

    ab_statistical_report.to_excel(
        writer,
        sheet_name="Statistical Evaluation",
        index=False
    )

    business_impact_report.to_excel(
        writer,
        sheet_name="Business Impact",
        index=False
    )

    scenario_report.to_excel(
        writer,
        sheet_name="Revenue Scenarios",
        index=False
    )

business_impact_report.to_csv(
    REPORT_DIR / "ab_business_impact.csv",
    index=False
)

scenario_report.to_csv(
    REPORT_DIR / "ab_revenue_scenarios.csv",
    index=False
)

print("\nFinal Experiment Decision:", experiment_decision)

print("\nManagement Report Exported Successfully!")

print("STATISTICS AND A/B TESTING MODULE COMPLETED!")
