from hashlib import sha256
from io import BytesIO
from math import ceil, isfinite

import pandas as pd
import plotly.express as px
import streamlit as st
from statsmodels.stats.proportion import proportion_confint

from analytics_assistant import EXAMPLES, Scenario, answer_question
from cloud.demo_assets import PHASE_ONE, PHASE_TWO
from fraud_demo import EXAMPLES as FRAUD_EXAMPLES, FEATURE_LABELS, synthetic_explanation
from payment_database import SQL_REPORT_DIR
from payment_kpis import KPI_DEFINITIONS, PROJECT_DIR, REPORT_DIR, SYNTHETIC_SOURCE, payment_kpis

public_assets = globals().get("PUBLIC_DEMO_ASSETS")
if public_assets is not None:
    REPORT_DIR = PROJECT_DIR / PHASE_ONE
    SQL_REPORT_DIR = PROJECT_DIR / PHASE_TWO


def asset_available(path):
    if public_assets is not None:
        return path.relative_to(PROJECT_DIR).as_posix() in public_assets
    return path.is_file()


def asset_bytes(path):
    if public_assets is not None:
        return public_assets[path.relative_to(PROJECT_DIR).as_posix()]
    return path.read_bytes()


st.set_page_config(
    page_title="FinGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>

.stApp {
    background-color: #0F172A;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #2DD4BF;
    font-size: 28px;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3 {
    color: #F8FAFC;
}

.stDownloadButton button {
    border-radius: 8px;
    border: 1px solid #14B8A6;
}

</style>
""", unsafe_allow_html=True)

st.title("🛡️ FinGuard AI")

st.subheader(
    "Financial Intelligence & Payment Analytics"
)

st.caption(
    "Data Science | Financial Analytics | "
    "Business Intelligence | Artificial Intelligence"
)

st.info(
    "Public portfolio demo using synthetic payments and simulated experiment results."
    if public_assets is not None
    else "Portfolio demonstration using synthetic financial transaction data."
)

st.divider()


@st.cache_data(max_entries=4)
def load_data(content):
    return pd.read_csv(BytesIO(content)), sha256(content).hexdigest()[:12]


def render_analytics_assistant(transactions, snapshot, experiment, experiment_snapshot, scenario=None):
    st.header("Analytics Assistant")
    st.caption("Ask about the full synthetic dataset. Name a country or payment method to narrow the answer.")
    st.caption(EXAMPLES)
    history = st.session_state.setdefault("analytics_history", [])
    if history and st.button("Clear chat", key="clear_analytics_chat"):
        history.clear()
    with st.container():
        prompt = st.chat_input(
            "Ask about synthetic payments or the A/B simulation", max_chars=300, key="analytics_question"
        )
        if prompt and prompt.strip():
            response = answer_question(
                prompt, transactions, snapshot, experiment=experiment,
                experiment_snapshot=experiment_snapshot, scenario=scenario,
                allow_local_model=public_assets is None,
            )
            history.extend([("user", prompt), ("assistant", response)])
            del history[:-20]
        for role, message in history:
            with st.chat_message(role):
                if role == "user":
                    st.text(message)
                else:
                    st.markdown(message)


@st.cache_data(max_entries=len(FRAUD_EXAMPLES))
def load_fraud_explanation(example):
    return synthetic_explanation(example)


def render_fraud_explainability():
    st.header("Fraud Explainability")
    st.caption("Synthetic prototype. This model is fitted on hand-authored examples.")
    example = st.selectbox("Synthetic transaction example", list(FRAUD_EXAMPLES), key="fraud_shap_example")
    explanation, inputs = load_fraud_explanation(example)
    baseline, score = st.columns(2)
    baseline.metric("Reference model score", f"{explanation['baseline_score']:.1%}")
    score.metric("Example model score", f"{explanation['prediction_score']:.1%}")
    st.caption(
        "The reference score is the model prediction at the mean transformed training inputs. "
        "Both percentages are outputs of the synthetic model."
    )
    contributions = explanation["feature_contributions"]
    st.table(
        pd.DataFrame([
            {
                "Scoring feature": FEATURE_LABELS[name],
                "Example input": inputs[name],
                "SHAP contribution (log-odds)": f"{value:+.3f}",
            }
            for name, value in contributions.items()
        ]),
        hide_index=True,
        alt="Signed amounts by which each scoring feature shifts the reference log-odds.",
    )
    st.write(
        f"Reference log-odds {explanation['baseline_log_odds']:+.3f} "
        f"plus total SHAP contribution {sum(contributions.values()):+.3f} "
        f"gives example log-odds {explanation['prediction_log_odds']:+.3f}."
    )
    st.caption(
        "Positive contributions raise the model score. Negative contributions lower it. "
        "Contributions add in log-odds before converting to a percentage."
    )


source_path = PROJECT_DIR / "transactions_cleaned.csv"
if not asset_available(source_path):
    st.error("The cleaned synthetic transaction dataset is missing.")
    st.stop()

df, transaction_snapshot = load_data(asset_bytes(source_path))

ab_path = REPORT_DIR / "ab_statistical_report.csv"
ab_result, experiment_snapshot = None, ""
if asset_available(ab_path):
    try:
        ab_data, experiment_snapshot = load_data(asset_bytes(ab_path))
        required = {
            "control_success_rate", "treatment_success_rate", "absolute_uplift_pp",
            "z_statistic", "p_value", "relative_uplift_percent", "confidence_lower_pp",
            "confidence_upper_pp", "control_sample_size", "treatment_sample_size", "business_decision",
        }
        if len(ab_data) == 1 and required <= set(ab_data.columns):
            row = ab_data.iloc[0].copy()
            for field in required - {"business_decision"}:
                row[field] = float(row[field])
            if all(isfinite(row[field]) for field in required - {"business_decision"}):
                ab_result = row
    except (OSError, ValueError):
        pass

st.success("Transaction Dataset Loaded Successfully!")

st.write("Total Records:", len(df))
st.sidebar.title("FinGuard AI")

st.sidebar.header("Dashboard Filters")

selected_countries = st.sidebar.multiselect(

    "Select Countries",

    options=sorted(df["country"].unique()),

    default=sorted(df["country"].unique()),
    key="countries"
)

selected_methods = st.sidebar.multiselect(

    "Select Payment Methods",

    options=sorted(df["payment_method"].unique()),

    default=sorted(df["payment_method"].unique()),
    key="methods"
)

filtered_df = df[

    df["country"].isin(selected_countries)

    &

    df["payment_method"].isin(selected_methods)

].copy()

if filtered_df.empty:

    st.warning(
        "No transactions match the selected filters."
    )

    render_analytics_assistant(df, transaction_snapshot, ab_result, experiment_snapshot)
    st.stop()

kpis = payment_kpis(filtered_df).iloc[0]
st.header("Executive Overview")
st.caption(KPI_DEFINITIONS)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Transactions",
    f"{kpis.total_transactions:,.0f}"
)

col2.metric(
    "Successful Transactions",
    f"{kpis.successful_transactions:,.0f}"
)

col3.metric(
    "Failed Transactions",
    f"{kpis.failed_transactions:,.0f}"
)

col4, col5, col6 = st.columns(3)

col4.metric(
    "Success Rate",
    f"{kpis.success_rate:.2f}%"
)

col5.metric(
    "Failure Rate",
    f"{kpis.failure_rate:.2f}%"
)

col6.metric(
    "Estimated Commission Revenue",
    f"SGD {kpis.estimated_revenue:,.2f}"
)

col7, col8 = st.columns(2)

col7.metric(
    "Total Transaction Value",
    f"SGD {kpis.total_volume:,.2f}"
)

col8.metric(
    "Successful Payment Volume",
    f"SGD {kpis.successful_volume:,.2f}"
)

st.divider()
st.header("Payment Performance Analytics")

chart_col1, chart_col2 = st.columns(2)

status_data = filtered_df["status"].value_counts().reset_index()

status_data.columns = ["Status", "Transactions"]

fig_status = px.pie(

    status_data,

    names="Status",

    values="Transactions",

    hole=0.65,

    title="Payment Success Distribution",

    color="Status",

    color_discrete_map={
        "Success": "#10B981",
        "Failed": "#EF4444"
    }
)

chart_col1.plotly_chart(
    fig_status,
    width="stretch",
    alt="Proportion of selected synthetic payment attempts by outcome."
)
method_data = filtered_df[
    "payment_method"
].value_counts().reset_index()

method_data.columns = [
    "Payment Method",
    "Transactions"
]

fig_method = px.pie(

    method_data,

    names="Payment Method",

    values="Transactions",

    hole=0.55,

    title="Payment Method Distribution"
)

chart_col2.plotly_chart(
    fig_method,
    width="stretch",
    alt="Number of selected synthetic attempts processed by each payment method."
)
st.subheader("Transaction Amount Analysis")

fig_amount = px.histogram(

    filtered_df,

    x="amount",

    color="status",

    nbins=40,

    title="Transaction Amount Distribution",

    labels={
        "amount": "Transaction Amount (SGD)"
    },

    color_discrete_map={
        "Success": "#10B981",
        "Failed": "#EF4444"
    },

    opacity=0.8
)

st.plotly_chart(
    fig_amount,
    width="stretch",
    alt="Spread of successful and failed synthetic attempts across SGD amount ranges."
)

st.divider()
st.header("Regional Performance Analytics")
country_kpis = payment_kpis(filtered_df, by="country").reset_index()
regional_col1, regional_col2 = st.columns(2)

fig_country = px.bar(

    country_kpis.sort_values(
        "success_rate",
        ascending=False
    ),

    x="country",

    y="success_rate",

    color="success_rate",

    text_auto=".2f",

    title="Country-wise Success Rate",

    color_continuous_scale="Teal",

    labels={
        "success_rate": "Success Rate (%)",
        "country": "Country"
    }
)

fig_country.update_yaxes(range=[0, 105])

regional_col1.plotly_chart(
    fig_country,
    width="stretch",
    alt="Percentage of selected synthetic attempts that succeeded in each country."
)
fig_revenue = px.bar(

    country_kpis.sort_values(
        "estimated_revenue",
        ascending=False
    ),

    x="country",

    y="estimated_revenue",

    color="estimated_revenue",

    title="Country-wise Estimated Revenue",

    color_continuous_scale="Blues",

    labels={
        "estimated_revenue": "Revenue (SGD)",
        "country": "Country"
    }
)

regional_col2.plotly_chart(
    fig_revenue,
    width="stretch",
    alt="Estimated commission earned on selected synthetic successes by country."
)
st.subheader("Regional Performance Report")

st.dataframe(

    country_kpis.round(2),

    width="stretch",
    alt="Attempt counts, success and failure rates, and estimated commission by country.",

    hide_index=True
)

st.download_button(

    label="Download Regional Report",

    data=country_kpis.to_csv(index=False),

    file_name="regional_performance.csv",

    mime="text/csv"
)

st.divider()
st.header("Payment Method Analytics")

method_kpis = payment_kpis(filtered_df, by="payment_method").reset_index()
method_col1, method_col2 = st.columns(2)

fig_failure = px.bar(

    method_kpis,

    x="payment_method",

    y="failure_rate",

    color="payment_method",

    text_auto=".2f",

    title="Payment Method Failure Rate",

    labels={
        "payment_method": "Payment Method",
        "failure_rate": "Failure Rate (%)"
    }
)

method_col1.plotly_chart(
    fig_failure,
    width="stretch",
    alt="Percentage of selected synthetic attempts that failed by payment method."
)

fig_method_revenue = px.bar(

    method_kpis,

    x="payment_method",

    y="estimated_revenue",

    color="payment_method",

    title="Revenue by Payment Method",

    labels={
        "payment_method": "Payment Method",
        "estimated_revenue": "Revenue (SGD)"
    }
)

method_col2.plotly_chart(
    fig_method_revenue,
    width="stretch",
    alt="Estimated commission earned on selected synthetic successes by payment method."
)

st.dataframe(
    method_kpis.round(2),
    width="stretch",
    alt="Attempt counts, success and failure rates, and estimated commission by payment method.",
    hide_index=True
)

st.divider()
st.header("Transaction Explorer")

st.caption(
    "Search, filter and analyze individual transactions."
)

explorer_col1, explorer_col2 = st.columns(2)

selected_status = explorer_col1.selectbox(

    "Transaction Status",

    ["All", "Success", "Failed"]
)

search_id = explorer_col2.text_input(

    "Search Transaction ID",

    placeholder="Enter transaction ID"
)

max_amount = max(1, ceil(df["amount"].max()))
amount_range = st.slider(

    "Transaction Amount Range (SGD)",

    min_value=0,

    max_value=max_amount,

    value=(0, max_amount)
)

explorer_df = filtered_df.copy()

if selected_status != "All":

    explorer_df = explorer_df[
        explorer_df["status"] == selected_status
    ]

if search_id.strip():

    explorer_df = explorer_df[

        explorer_df["transaction_id"]
        .astype(str)
        .str.contains(
            search_id.strip(),
            regex=False
        )
    ]

explorer_df = explorer_df[

    explorer_df["amount"].between(

        amount_range[0],

        amount_range[1]
    )
]
st.metric(

    "Matching Transactions",

    f"{len(explorer_df):,}"
)

st.dataframe(

    explorer_df,

    width="stretch",
    alt="Synthetic transactions matching the status, ID, and amount filters.",

    hide_index=True,

    height=450
)

st.download_button(

    label="Download Filtered Transactions",

    data=explorer_df.assign(data_source=SYNTHETIC_SOURCE).to_csv(index=False),

    file_name="finguard_filtered_transactions.csv",

    mime="text/csv"
)

st.divider()
st.header("Statistical Analysis")

stat_col1, stat_col2, stat_col3 = st.columns(3)

stat_col1.metric(
    "Mean Transaction",
    f"SGD {filtered_df['amount'].mean():,.2f}"
)

stat_col2.metric(
    "Median Transaction",
    f"SGD {filtered_df['amount'].median():,.2f}"
)

stat_col3.metric(
    "Standard Deviation",
    f"SGD {filtered_df['amount'].std():,.2f}"
)

stat_col4, stat_col5, stat_col6 = st.columns(3)

stat_col4.metric(
    "Variance",
    f"{filtered_df['amount'].var():,.2f}"
)

stat_col5.metric(
    "Skewness",
    f"{filtered_df['amount'].skew():.4f}"
)

stat_col6.metric(
    "Excess Kurtosis",
    f"{filtered_df['amount'].kurt():.4f}"
)
fig_box = px.box(

    filtered_df,

    x="country",

    y="amount",

    color="country",

    title="Statistical Distribution by Country",

    labels={
        "country": "Country",
        "amount": "Transaction Amount (SGD)"
    }
)

st.plotly_chart(
    fig_box,
    width="stretch",
    alt="Median, spread, and extremes of selected synthetic transaction amounts by country."
)
st.subheader("Payment Success Confidence Interval")

success_count = int(kpis.successful_transactions)
sample_count = int(kpis.total_transactions)

ci_lower, ci_upper = proportion_confint(

    count=success_count,

    nobs=sample_count,

    alpha=0.05,

    method="wilson"
)

ci_col1, ci_col2, ci_col3 = st.columns(3)

ci_col1.metric(
    "Observed Success Rate",
    f"{success_count / sample_count * 100:.2f}%"
)

ci_col2.metric(
    "95% CI - Lower Bound",
    f"{ci_lower * 100:.2f}%"
)

ci_col3.metric(
    "95% CI - Upper Bound",
    f"{ci_upper * 100:.2f}%"
)

st.caption(
    "Wilson confidence interval calculated "
    "from the selected transaction records."
)
with st.expander("Hypothesis Testing Results"):

    report_path = REPORT_DIR / "hypothesis_testing_report.csv"

    if asset_available(report_path):

        hypothesis_data, _ = load_data(asset_bytes(report_path))

        st.dataframe(
            hypothesis_data,
            width="stretch",
            alt="Test statistics, p-values, and decisions for two synthetic amount comparisons.",
            hide_index=True
        )

    else:

        st.warning(
            "Run statistical_analysis.py first."
        )


with st.expander("Chi-Square Test Results"):

    chi_path = REPORT_DIR / "chi_square_report.csv"

    if asset_available(chi_path):

        chi_data, _ = load_data(asset_bytes(chi_path))

        st.dataframe(
            chi_data,
            width="stretch",
            alt="Association between payment method and status in the full synthetic fixture.",
            hide_index=True
        )

    else:

        st.warning(
            "Chi-Square report not found."
        )

st.caption(
    "Exported hypothesis reports use the full dataset, "
    "not the current sidebar filters."
)

st.divider()
st.header("A/B Testing & Experimentation", anchor="a-b-testing-experimentation")

st.caption(
    "Simulated experiment comparing existing "
    "and new payment processing systems."
)

scenario = None
if ab_result is not None:

    ab_col1, ab_col2, ab_col3 = st.columns(3)

    ab_col1.metric(
        "Control Success Rate",
        f"{ab_result['control_success_rate']:.2f}%"
    )

    ab_col2.metric(
        "Treatment Success Rate",
        f"{ab_result['treatment_success_rate']:.2f}%"
    )

    ab_col3.metric(
        "Absolute Uplift",
        f"{ab_result['absolute_uplift_pp']:.2f} pp"
    )

    ab_col4, ab_col5, ab_col6 = st.columns(3)

    ab_col4.metric(
        "Z-Statistic",
        f"{ab_result['z_statistic']:.4f}"
    )

    ab_col5.metric(
        "P-Value",
        f"{ab_result['p_value']:.3e}"
    )

    ab_col6.metric(
        "Relative Uplift",
        f"{ab_result['relative_uplift_percent']:.2f}%"
    )

    st.caption(
        f"95% uplift interval: {ab_result['confidence_lower_pp']:.2f} to "
        f"{ab_result['confidence_upper_pp']:.2f} percentage points."
    )
    st.info(
        f"Simulated decision: {ab_result['business_decision']}"
    )

    comparison_data = pd.DataFrame({

        "Payment System": [
            "Existing System",
            "New System"
        ],

        "Success Rate": [
            ab_result["control_success_rate"],
            ab_result["treatment_success_rate"]
        ]
    })

    fig_ab = px.bar(

        comparison_data,

        x="Payment System",

        y="Success Rate",

        color="Payment System",

        text_auto=".2f",

        title="A/B Testing Performance Comparison"
    )

    fig_ab.update_yaxes(range=[0, 105])

    st.plotly_chart(
        fig_ab,
        width="stretch",
        alt="Observed success rates for the two arms of the payment simulation."
    )

    st.subheader("Business Impact Simulator")

    monthly_volume = st.number_input(

        "Monthly Transactions",

        min_value=1000,

        value=100000,

        step=1000
    )

    average_value = st.number_input(

        "Average Transaction Value (SGD)",

        min_value=1.0,

        value=250.0
    )

    commission = st.slider(

        "Commission Rate (%)",

        min_value=0.5,

        max_value=5.0,

        value=2.0
    )

    scenario = Scenario(monthly_volume, average_value, commission)
    additional_payments, additional_revenue = scenario.project(ab_result["absolute_uplift_pp"])

    impact_col1, impact_col2 = st.columns(2)

    impact_col1.metric(
        "Additional Monthly Payments",
        f"{additional_payments:,.0f}"
    )

    impact_col2.metric(
        "Estimated Monthly Revenue Increase",
        f"SGD {additional_revenue:,.2f}"
    )

    st.caption(
        "Hypothetical projections assuming "
        "the simulated treatment effect persists."
    )


else:
    st.warning("Run ab_testing.py to generate the simulated experiment report.")

st.divider()
render_analytics_assistant(df, transaction_snapshot, ab_result, experiment_snapshot, scenario)

st.divider()
render_fraud_explainability()

st.divider()
st.sidebar.divider()

st.sidebar.header("Navigation")

st.sidebar.markdown("""
- [Executive Overview](#executive-overview)
- [Payment Performance](#payment-performance-analytics)
- [Regional Analytics](#regional-performance-analytics)
- [Payment Methods](#payment-method-analytics)
- [Transaction Explorer](#transaction-explorer)
- [Statistical Analysis](#statistical-analysis)
- [A/B Testing](#a-b-testing-experimentation)
- [Analytics Assistant](#analytics-assistant)
- [Fraud Explainability](#fraud-explainability)
- [Report Center](#report-center)
""")

st.sidebar.divider()

st.sidebar.caption(
    "FinGuard AI v1.0 | Portfolio Demonstration"
)

st.header("Report Center")

st.caption(
    "Download generated financial, statistical "
    "and executive management reports for synthetic data."
)

report_files = {

    "Financial Management Report":
        "FinGuard_Management_Report.xlsx",

    "Executive Business Report":
        "FinGuard_Executive_Report.xlsx",

    "A/B Testing Management Report":
        "FinGuard_AB_Testing_Report.xlsx",

    "Revenue Contribution Report":
        "revenue_contribution_report.csv",

    "Hypothesis Testing Report":
        "hypothesis_testing_report.csv",

    "Chi-Square Report":
        "chi_square_report.csv",

    "Business Recommendations":
        "business_recommendations.txt"
}

sql_reports = {"FinGuard_Executive_Report.xlsx", "revenue_contribution_report.csv"}

for report_name, file_path in report_files.items():
    path = REPORT_DIR / file_path
    source = "Phase 1 synthetic report"
    if file_path in sql_reports and asset_available(SQL_REPORT_DIR / file_path):
        path = SQL_REPORT_DIR / file_path
        source = "Phase 2 synthetic SQL report"

    if asset_available(path):

        mime_types = {
            ".xlsx": (
                "application/vnd.openxmlformats-"
                "officedocument.spreadsheetml.sheet"
            ),
            ".csv": "text/csv",
            ".txt": "text/plain"
        }

        st.download_button(

            label=f"Download {report_name}",

            data=asset_bytes(path),

            file_name=path.name,
            help=source,

            mime=mime_types.get(
                path.suffix,
                "application/octet-stream"
            ),

            key=f"report_{path.name}"
        )

    else:

        st.caption(
            f"{report_name} - Not generated yet"
        )

st.divider()

with st.expander("About FinGuard AI"):

    st.markdown("""
    ### Project Objective

    FinGuard AI is a financial analytics
    portfolio project designed to analyze
    payment performance, revenue opportunities
    and statistical experiments.

    ### Technology Stack

    - Python
    - Pandas
    - NumPy
    - SQLite
    - Advanced SQL
    - SciPy
    - Statsmodels
    - Streamlit
    - Plotly
    - Matplotlib
    - Seaborn

    ### Dataset

    Synthetic financial transaction data
    representing six Southeast Asian markets.

    ### Disclaimer

    This application is an educational
    portfolio demonstration and does not
    represent actual financial institutions
    or real customer transactions.
    """)

st.caption(
    "FinGuard AI v1.0 | "
    "Developed by Ujjwal Sahu | "
    "Data Science Portfolio Project"
)
