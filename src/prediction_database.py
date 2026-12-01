
import sqlite3
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "prediction_history.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def initialise_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                churn_probability REAL NOT NULL,
                predicted_label TEXT NOT NULL,
                threshold REAL NOT NULL,
                customer_details TEXT NOT NULL
            )
        """)
        connection.commit()


def save_prediction(customer_details, probability, predicted_label, threshold):
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO prediction_history (
                churn_probability,
                predicted_label,
                threshold,
                customer_details
            )
            VALUES (?, ?, ?, ?)
        """, (
            float(probability),
            str(predicted_label),
            float(threshold),
            json.dumps(customer_details, default=str)
        ))
        connection.commit()


def get_prediction_history():
    with get_connection() as connection:
        return pd.read_sql_query("""
            SELECT
                id,
                created_at,
                churn_probability,
                predicted_label,
                threshold,
                customer_details
            FROM prediction_history
            ORDER BY id DESC
        """, connection)


def clear_prediction_history():
    with get_connection() as connection:
        connection.execute("DELETE FROM prediction_history")
        connection.commit()
