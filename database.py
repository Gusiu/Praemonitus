"""SQLite history of predictions. Queries use parameters (?), never string formatting.
No user data is stored."""

import csv
import io
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

# The PRAEMONITUS_DB environment variable can point to another database file.
DEFAULT_DB_PATH = Path(os.environ.get("PRAEMONITUS_DB", Path(__file__).parent / "predictions.db"))
SOURCES = ("streamlit", "cli", "batch")

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  model_id TEXT NOT NULL,
  source TEXT NOT NULL,
  input_json TEXT NOT NULL,
  probability REAL NOT NULL,
  threshold REAL NOT NULL,
  prediction INTEGER NOT NULL,
  out_of_range INTEGER NOT NULL,
  latency_ms REAL NOT NULL
)
"""

COLUMNS = [
    "id",
    "created_at",
    "model_id",
    "source",
    "input_json",
    "probability",
    "threshold",
    "prediction",
    "out_of_range",
    "latency_ms",
]


def connect(db_path):
    """Open the database and create the table if it does not exist yet.

    Each operation opens its own connection, because Streamlit runs the whole script
    again on every interaction.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def save_prediction(db_path, result, source):
    """Save one prediction (a result of predictor.predict) and return its id.

    The time is stored in UTC, in ISO 8601 format.
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    row = (
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        result["model_id"],
        source,
        json.dumps(result["inputs"], sort_keys=True),
        result["probability"],
        result["threshold"],
        result["prediction"],
        int(bool(result["out_of_range_fields"])),
        result["latency_ms"],
    )
    with closing(connect(db_path)) as conn:
        cursor = conn.execute(
            "INSERT INTO predictions (created_at, model_id, source, input_json, probability,"
            " threshold, prediction, out_of_range, latency_ms)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            row,
        )
        conn.commit()
        return cursor.lastrowid


def get_history(db_path, limit=50, prediction=None):
    """The most recent predictions first; prediction=0 or 1 shows only one decision."""
    query = "SELECT * FROM predictions"
    params = []
    if prediction is not None:
        query += " WHERE prediction = ?"
        params.append(prediction)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with closing(connect(db_path)) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def history_csv_text(db_path):
    """The whole history as CSV text, oldest first."""
    with closing(connect(db_path)) as conn:
        rows = conn.execute("SELECT * FROM predictions ORDER BY id").fetchall()
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    # Values by column name, so they always match the header.
    writer.writerows([row[column] for column in COLUMNS] for row in rows)
    return buffer.getvalue()


def export_csv(db_path, path):
    """Write the whole history to a CSV file and return the number of rows."""
    text = history_csv_text(db_path)
    Path(path).write_text(text, encoding="utf-8")
    return text.count("\n") - 1
