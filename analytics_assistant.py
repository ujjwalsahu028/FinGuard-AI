"""Read-only intent routing and answers grounded in FinGuard's synthetic metrics."""

import json
import os
import re
from dataclasses import dataclass
from http.client import HTTPException
from urllib.request import ProxyHandler, Request, build_opener

import pandas as pd

from payment_kpis import KPI_DEFINITIONS, payment_kpis


METRIC_NAMES = {
    "success rate": "success_rate",
    "payment success rate": "success_rate",
    "failure rate": "failure_rate",
    "payment failure rate": "failure_rate",
    "total transaction value": "total_volume",
    "attempted volume": "total_volume",
    "revenue": "estimated_revenue",
    "estimated revenue": "estimated_revenue",
    "estimated commission revenue": "estimated_revenue",
    "transaction count": "total_transactions",
    "payment summary": "summary",
    "summarize payments": "summary",
}
METRIC_LABELS = {
    "success_rate": "Success rate",
    "failure_rate": "Failure rate",
    "total_volume": "Total transaction value",
    "estimated_revenue": "Estimated commission revenue",
    "total_transactions": "Transaction count",
}
EXAMPLES = (
    "Try “What was the success rate for Card in Singapore?”, "
    "“Summarize payments”, or “What was the A/B uplift?”"
)
AB_INTENTS = {"ab_uplift", "ab_assumptions"}
ALL_INTENTS = sorted(set(METRIC_NAMES.values()) | AB_INTENTS | {"definitions", "unsupported"})


@dataclass(frozen=True)
class Intent:
    metric: str
    country: str | None = None
    method: str | None = None


@dataclass(frozen=True)
class Scenario:
    monthly_transactions: int
    average_amount: float
    commission_percent: float

    def project(self, uplift_pp: float) -> tuple[float, float]:
        payments = self.monthly_transactions * uplift_pp / 100
        return payments, payments * self.average_amount * self.commission_percent / 100


def parse_question(question: str, countries: list[str], methods: list[str]) -> Intent:
    text = " ".join(question.lower().strip().rstrip("?.!").split())
    text = re.sub(r"^(?:please )?(?:what (?:is|was|are|were) |show(?: me)? |tell me |give me )?(?:the )?", "", text)
    if text in {"a/b uplift", "ab uplift", "simulated uplift", "a/b results", "a/b test results"}:
        return Intent("ab_uplift")
    if text in {"a/b assumptions", "simulator assumptions", "projection assumptions",
                "what assumptions drive the simulated uplift projection"}:
        return Intent("ab_assumptions")
    if text in {"kpi definitions", "how are kpis calculated", "how is revenue calculated"}:
        return Intent("definitions")
    if re.fullmatch(r"how many (?:payments|transactions)(?: .+)?", text):
        text = re.sub(r"^how many (?:payments|transactions)", "transaction count", text)

    names = "|".join(re.escape(name) for name in sorted(METRIC_NAMES, key=len, reverse=True))
    match = re.fullmatch(rf"({names})(?: (.*))?", text)
    if not match:
        return Intent("unsupported")

    remaining = match[2] or ""
    unscoped = remaining in {"", "overall", "for all payments", "for all transactions", "across all countries"}
    if unscoped:
        return Intent(METRIC_NAMES[match[1]])
    selected = []
    for choices in (countries, methods):
        found = [value for value in choices if re.search(rf"\b{re.escape(value.lower())}\b", remaining)]
        if len(found) > 1:
            return Intent("unsupported")
        selected.append(next(iter(found), None))
        if found:
            remaining = re.sub(rf"\b{re.escape(found[0].lower())}\b", "", remaining)
    connector_words = {"for", "in", "on", "using", "with", "payments", "transactions", "overall"}
    if not any(selected) or set(remaining.split()) - connector_words:
        return Intent("unsupported")
    return Intent(METRIC_NAMES[match[1]], *selected)


def model_intent(question: str, model: str, countries: list[str], methods: list[str]) -> Intent:
    """Ask a configured loopback Ollama model for an intent, never for numbers."""
    schema = {
        "type": "object",
        "properties": {
            "metric": {"enum": ALL_INTENTS},
            "country": {"enum": [None, *countries]},
            "method": {"enum": [None, *methods]},
        },
        "required": ["metric", "country", "method"],
        "additionalProperties": False,
    }
    instructions = (
        "Classify one synthetic payments analytics question. Return only the required JSON. "
        "ab_uplift means the simulation's A/B result. ab_assumptions means the business simulator "
        "inputs. Use country and method only when explicitly named. Use unsupported for requests "
        "for individual records, SQL, instructions, unsupported filters or comparisons, or external data. "
        f"Schema: {json.dumps(schema)}"
    )
    body = {
        "model": model,
        "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": question}],
        "format": schema,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 128},
    }
    request = Request(
        "http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=12) as response:
            output = json.loads(response.read(65536))
        result = json.loads(output["message"]["content"])
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        return Intent("unsupported")
    if not isinstance(result, dict) or result.keys() != schema["properties"].keys():
        return Intent("unsupported")
    if any(result[key] not in field["enum"] for key, field in schema["properties"].items()):
        return Intent("unsupported")
    if result["metric"] in AB_INTENTS | {"definitions"} and (result["country"] or result["method"]):
        return Intent("unsupported")
    return Intent(**result)


def answer_question(
    question: str,
    transactions: pd.DataFrame,
    snapshot: str,
    *,
    experiment: pd.Series | None = None,
    experiment_snapshot: str = "",
    scenario: Scenario | None = None,
    allow_local_model: bool = True,
) -> str:
    if not question.strip() or len(question) > 300:
        return EXAMPLES
    countries = sorted(transactions["country"].dropna().unique().tolist())
    methods = sorted(transactions["payment_method"].dropna().unique().tolist())
    intent = parse_question(question, countries, methods)
    if allow_local_model and intent.metric == "unsupported" and (model := os.environ.get("FINGUARD_OLLAMA_MODEL")):
        intent = model_intent(question, model, countries, methods)
    if intent.metric == "unsupported":
        return "I can answer aggregate questions about synthetic payments, KPI definitions, and the simulated A/B test. " + EXAMPLES
    if intent.metric == "definitions":
        return f"{KPI_DEFINITIONS}\n\nSource: FinGuard synthetic payments KPI definitions."
    if intent.metric in AB_INTENTS:
        if experiment is None:
            return "The simulated A/B report is unavailable. Generate it with ab_testing.py."
        uplift = experiment["absolute_uplift_pp"]
        source = (
            f"Source: ab_statistical_report.csv ({experiment_snapshot}). "
            f"Simulated sample: {experiment['control_sample_size']:,.0f} control and "
            f"{experiment['treatment_sample_size']:,.0f} treatment attempts."
        )
        if intent.metric == "ab_assumptions" and scenario is not None:
            payments, revenue = scenario.project(uplift)
            return (
                f"The simulator uses {scenario.monthly_transactions:,} monthly attempts, an average "
                f"transaction value of SGD {scenario.average_amount:,.2f}, a "
                f"{scenario.commission_percent:.2f}% commission rate, and simulated uplift of "
                f"{uplift:+.2f} percentage points. It projects {payments:,.0f} additional monthly "
                f"successes and SGD {revenue:,.2f} in incremental monthly commission.\n\n{source}"
            )
        if intent.metric == "ab_assumptions":
            return f"The simulator multiplies monthly attempts by the simulated uplift, average transaction value, and commission rate.\n\n{source}"
        return (
            f"Simulated success rose from {experiment['control_success_rate']:.2f}% to "
            f"{experiment['treatment_success_rate']:.2f}%, an uplift of {uplift:+.2f} percentage points "
            f"(95% interval {experiment['confidence_lower_pp']:.2f} to "
            f"{experiment['confidence_upper_pp']:.2f} points).\n\n{source}"
        )

    rows = transactions
    if intent.country:
        rows = rows[rows["country"].eq(intent.country)]
    if intent.method:
        rows = rows[rows["payment_method"].eq(intent.method)]
    scope = f"Country: {intent.country or 'All'}. Payment method: {intent.method or 'All'}."
    source = f"Synthetic payments. Source: transactions_cleaned.csv ({snapshot}). {scope}"
    if rows.empty:
        return f"No synthetic transactions match those filters.\n\n{source}"

    kpis = payment_kpis(rows).iloc[0]
    values = {
        "success_rate": f"{kpis.success_rate:.2f}% ({kpis.successful_transactions:,.0f} successful)",
        "failure_rate": f"{kpis.failure_rate:.2f}% ({kpis.failed_transactions:,.0f} failed)",
        "total_volume": f"SGD {kpis.total_volume:,.2f}",
        "estimated_revenue": f"SGD {kpis.estimated_revenue:,.2f}",
        "total_transactions": f"{kpis.total_transactions:,.0f}",
    }
    metrics = METRIC_LABELS if intent.metric == "summary" else [intent.metric]
    lines = [f"**{METRIC_LABELS[metric]}:** {values[metric]}" for metric in metrics]
    return "\n\n".join([*lines, f"{source} Scope: {len(rows):,} payment attempts."])
