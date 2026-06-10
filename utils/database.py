from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from config import DB_PATH


class Database:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('admin', 'user')),
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    input_json TEXT NOT NULL,
                    credit_score INTEGER NOT NULL,
                    risk_category TEXT NOT NULL,
                    approval_recommendation TEXT NOT NULL,
                    probability REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id)
                );

                CREATE TABLE IF NOT EXISTS datasets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    original_filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    cleaned_path TEXT,
                    rows_count INTEGER NOT NULL,
                    columns_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id)
                );
                """
            )

    def create_user(self, name: str, email: str, password_hash: str, role: str) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO users (name, email, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name, email.lower().strip(), password_hash, role, datetime.utcnow().isoformat()),
            )
            return int(cur.lastrowid)

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (email.lower().strip(),)).fetchone()
            return dict(row) if row else None

    def list_users(self) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT id, name, email, role, created_at FROM users ORDER BY created_at DESC",
                conn,
            )

    def delete_user(self, user_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM users WHERE id = ? AND role != 'admin'", (user_id,))

    def log_prediction(
        self,
        user_id: int | None,
        inputs: dict[str, Any],
        credit_score: int,
        risk_category: str,
        recommendation: str,
        probability: float,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions (
                    user_id, input_json, credit_score, risk_category,
                    approval_recommendation, probability, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    json.dumps(inputs),
                    credit_score,
                    risk_category,
                    recommendation,
                    probability,
                    datetime.utcnow().isoformat(),
                ),
            )
            return int(cur.lastrowid)

    def list_predictions(self) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                """
                SELECT p.id, u.email AS user_email, p.credit_score, p.risk_category,
                       p.approval_recommendation, p.probability, p.created_at
                FROM predictions p
                LEFT JOIN users u ON u.id = p.user_id
                ORDER BY p.created_at DESC
                """,
                conn,
            )

    def log_dataset(
        self,
        user_id: int | None,
        original_filename: str,
        stored_path: str,
        cleaned_path: str | None,
        rows_count: int,
        columns_count: int,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO datasets (
                    user_id, original_filename, stored_path, cleaned_path,
                    rows_count, columns_count, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    original_filename,
                    stored_path,
                    cleaned_path,
                    rows_count,
                    columns_count,
                    datetime.utcnow().isoformat(),
                ),
            )
            return int(cur.lastrowid)

    def list_datasets(self) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM datasets ORDER BY created_at DESC",
                conn,
            )
