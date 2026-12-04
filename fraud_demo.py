"""Small hand-authored synthetic cases for the fraud explanation demo."""

import pandas as pd

from fraud_model import compare_fraud_baselines, prior_transactions_24h


EXAMPLES = {
    "Low amount, no recent transactions": "low",
    "High amount, no recent transactions": "high",
    "Moderate amount, two recent transactions": "repeat",
}
FEATURE_LABELS = {
    "log1p_amount_sgd": "Transaction amount",
    "log1p_prior_transactions_24h": "Prior transactions in 24 hours",
}


def synthetic_explanation(example: str) -> tuple[dict[str, object], dict[str, str]]:
    """Fit the existing pipeline on synthetic training events and explain one held-out event."""
    training = [
        ("t1", "09:00", "a", 70, "0"),
        ("t2", "09:05", "a", 90, "0"),
        ("t3", "09:07", "a", 180, "1"),
        ("t4", "10:00", "b", 780, "1"),
        ("t5", "10:10", "b", 650, "1"),
        ("t6", "11:00", "c", 220, "0"),
        ("t7", "11:04", "c", 230, "0"),
        ("t8", "11:06", "c", 250, "1"),
        ("t9", "12:00", "d", 950, "1"),
        ("t10", "13:00", "e", 120, "0"),
    ]
    test = [
        ("prior-1", "08:00", "demo-repeat", 180),
        ("prior-2", "08:10", "demo-repeat", 240),
        ("repeat", "08:20", "demo-repeat", 300),
        ("low", "08:20", "demo-low", 100),
        ("high", "08:20", "demo-high", 900),
    ]
    rows = [
        (identifier, f"2026-06-01T{time}:00Z", label, "2026-06-02T00:00:00Z", amount, entity)
        for identifier, time, entity, amount, label in training
    ] + [
        (identifier, f"2026-06-20T{time}:00Z", None, None, amount, entity)
        for identifier, time, entity, amount in test
    ]
    events = pd.DataFrame(rows, columns=[
        "transaction_id", "event_at", "fraud_label", "label_available_at", "amount_sgd", "entity_id",
    ])
    identifier = EXAMPLES[example]
    evaluation = compare_fraud_baselines(
        events,
        threshold_sgd=500,
        score_threshold=0.5,
        train_end="2026-06-10T00:00:00Z",
        validation_end="2026-06-20T00:00:00Z",
        as_of="2026-06-30T00:00:00Z",
        entity_column="entity_id",
        explain_transaction_id=identifier,
    )
    example_row = events.index[events["transaction_id"].eq(identifier)][0]
    history = prior_transactions_24h(events["entity_id"], pd.to_datetime(events["event_at"], utc=True))
    inputs = {
        "log1p_amount_sgd": f"SGD {events.at[example_row, 'amount_sgd']:,.2f}",
        "log1p_prior_transactions_24h": str(history.at[example_row]),
    }
    return evaluation["explanation"], inputs
