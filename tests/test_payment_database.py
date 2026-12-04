import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import pandas as pd

from payment_database import SCHEMA_VERSION, TRANSACTION_COLUMNS, refresh_payment_database


class PaymentDatabaseTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "payments.db"
        self.rows = [
            (1, "Singapore", 120.0, "Success", "Card"),
            (2, "Malaysia", 80.25, "Failed", "Bank"),
        ]

    def refresh(self, rows):
        refresh_payment_database(self.path, pd.DataFrame(rows, columns=TRANSACTION_COLUMNS))

    def snapshot(self):
        with closing(sqlite3.connect(self.path)) as conn:
            return conn.execute("SELECT * FROM transactions ORDER BY transaction_id").fetchall()

    def test_refresh_replaces_the_snapshot_and_preserves_schema(self):
        self.refresh(self.rows)
        with closing(sqlite3.connect(self.path)) as conn:
            schema = conn.execute("SELECT name, rootpage, sql FROM sqlite_schema").fetchall()
        replacement = [(3, "Thailand", 10.5, "Pending", "Wallet")]
        self.refresh(replacement)
        self.refresh(replacement)
        self.assertEqual(self.snapshot(), replacement)
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone(), (SCHEMA_VERSION,))
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone(), ("ok",))
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(conn.execute("SELECT name, rootpage, sql FROM sqlite_schema").fetchall(), schema)

    def test_invalid_rows_roll_back_a_partially_inserted_refresh(self):
        self.refresh(self.rows)
        valid = (10, "Vietnam", 30.0, "Success", "Wallet")
        for bad in [
            valid,
            (None, "Singapore", 10.0, "Success", "Card"),
            (11, "Unknown", 10.0, "Success", "Card"),
            (11, "Singapore", 10.0, "Failed", "Unknown"),
            (11, "Singapore", 10.0, "Unknown", "Card"),
            (11, "Singapore", -1.0, "Failed", "Card"),
            (11, "Singapore", float("inf"), "Failed", "Card"),
            (11, "Singapore", float("nan"), "Failed", "Card"),
        ]:
            with self.subTest(row=bad):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.refresh([valid, bad])
                self.assertEqual(self.snapshot(), self.rows)

    def test_failed_initial_refresh_leaves_no_partial_schema(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.refresh([self.rows[0], self.rows[0]])
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone(), (0,))
            self.assertEqual(conn.execute("SELECT name FROM sqlite_schema").fetchall(), [])
        self.refresh(self.rows)
        self.assertEqual(self.snapshot(), self.rows)

    def test_refuses_to_refresh_from_an_empty_dataset(self):
        self.refresh(self.rows)
        with self.assertRaisesRegex(ValueError, "empty dataset"):
            self.refresh([])
        self.assertEqual(self.snapshot(), self.rows)

    def test_refuses_to_overwrite_an_unversioned_legacy_database(self):
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("CREATE TABLE transactions (amount REAL)")
            conn.execute("INSERT INTO transactions VALUES (15)")
        original = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "new output path"):
            self.refresh(self.rows)
        self.assertEqual(self.path.read_bytes(), original)
