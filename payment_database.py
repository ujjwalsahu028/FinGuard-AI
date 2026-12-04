"""Constrained, transactional SQLite snapshots of the synthetic fixtures."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from payment_kpis import COMMISSION_RATES, REPORT_ROOT


SQL_REPORT_DIR = REPORT_ROOT / "phase2"
SCHEMA_VERSION = 1
TRANSACTION_COLUMNS = ["transaction_id", "country", "amount", "status", "payment_method"]
COUNTRIES = {
    "Singapore": "SGD",
    "Malaysia": "MYR",
    "Indonesia": "IDR",
    "Thailand": "THB",
    "Vietnam": "VND",
    "Philippines": "PHP",
}

SCHEMA = (
    """CREATE TABLE countries (
        country TEXT PRIMARY KEY,
        currency TEXT NOT NULL,
        region TEXT NOT NULL
    ) STRICT""",
    """CREATE TABLE payment_methods (
        payment_method TEXT PRIMARY KEY,
        commission_rate REAL NOT NULL CHECK (commission_rate BETWEEN 0 AND 1)
    ) STRICT""",
    """CREATE TABLE transactions (
        transaction_id INT PRIMARY KEY CHECK (transaction_id > 0),
        country TEXT NOT NULL REFERENCES countries(country),
        amount REAL NOT NULL CHECK (amount > 0 AND amount < 1e999),
        status TEXT NOT NULL CHECK (status IN ('Success', 'Failed', 'Pending')),
        payment_method TEXT NOT NULL REFERENCES payment_methods(payment_method)
    ) STRICT""",
    "CREATE INDEX transactions_country ON transactions(country)",
    "CREATE INDEX transactions_method ON transactions(payment_method)",
)


def refresh_payment_database(path: Path, transactions: pd.DataFrame) -> None:
    """Publish a complete validated snapshot or roll back to the previous one."""
    if transactions.empty:
        raise ValueError("Cannot refresh a payment database from an empty dataset.")
    rows = transactions.loc[:, TRANSACTION_COLUMNS].itertuples(index=False, name=None)

    with closing(sqlite3.connect(path, timeout=30)) as conn, conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            if conn.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                raise ValueError("Use a new output path for the constrained SQLite snapshot.")
            for statement in SCHEMA:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported SQLite schema version: {version}.")

        conn.execute("DELETE FROM transactions")
        conn.execute("DELETE FROM countries")
        conn.execute("DELETE FROM payment_methods")
        conn.executemany(
            "INSERT INTO countries (country, currency, region) VALUES (?, ?, ?)",
            ((country, currency, "Southeast Asia") for country, currency in COUNTRIES.items()),
        )
        conn.executemany(
            "INSERT INTO payment_methods (payment_method, commission_rate) VALUES (?, ?)",
            COMMISSION_RATES.items(),
        )
        conn.executemany(
            """INSERT INTO transactions (transaction_id, country, amount, status, payment_method)
               VALUES (?, ?, ?, ?, ?)""",
            rows,
        )
