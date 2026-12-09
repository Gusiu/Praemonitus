"""Historia predykcji w SQLite: czas, dane wejściowe, prawdopodobieństwo i decyzja.

Baza nie przechowuje danych osobowych. Zapytania przekazują wartości jako parametry (?),
nigdy przez sklejanie napisów, więc tekst z formularza nie może zmienić zapytania.
"""

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

# Zmienna środowiskowa PRAEMONITUS_DB może wskazać inny plik bazy.
DEFAULT_DB_PATH = Path(os.environ.get("PRAEMONITUS_DB", Path(__file__).parent / "predictions.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  input_json TEXT NOT NULL,
  probability REAL NOT NULL,
  prediction INTEGER NOT NULL
)
"""
COLUMNS = ["id", "created_at", "input_json", "probability", "prediction"]


def connect(db_path):
    """Otwiera bazę i tworzy tabelę, jeśli jeszcze jej nie ma.

    Każda operacja otwiera własne połączenie, bo Streamlit przy każdym kliknięciu
    uruchamia cały skrypt od nowa.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    # CREATE TABLE IF NOT EXISTS zostawia tabelę z wersji 1.x, która ma inne kolumny.
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(predictions)")]
    if columns != COLUMNS:
        conn.close()
        raise ValueError(f"{db_path} was created by an older version of Praemonitus; delete it or set PRAEMONITUS_DB")
    return conn


def save_prediction(db_path, inputs, probability, prediction):
    """Zapisuje jedną predykcję i zwraca jej id. Czas jest w UTC, w formacie ISO 8601."""
    row = (
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        json.dumps(inputs, sort_keys=True),
        probability,
        prediction,
    )
    with closing(connect(db_path)) as conn:
        cursor = conn.execute(
            "INSERT INTO predictions (created_at, input_json, probability, prediction)"
            " VALUES (?, ?, ?, ?)",
            row,
        )
        conn.commit()
        return cursor.lastrowid


def get_history(db_path, limit=50):
    """Ostatnie predykcje, od najnowszej."""
    with closing(connect(db_path)) as conn:
        rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(row) for row in rows]
