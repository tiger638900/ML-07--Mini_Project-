"""SQLite experiment and prediction history store."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from backend.config import DB_PATH, ensure_directories


def _get_conn() -> sqlite3.Connection:
    ensure_directories()
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the prediction_history table if it does not exist."""
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                state TEXT NOT NULL,
                month_name TEXT NOT NULL,
                begin_time INTEGER NOT NULL,
                magnitude REAL,
                magnitude_type TEXT,
                begin_lat REAL,
                begin_lon REAL,
                inputs_json TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                predicted_class INTEGER NOT NULL,
                predicted_label TEXT NOT NULL,
                prediction_score REAL,
                score_type TEXT NOT NULL,
                threshold REAL NOT NULL,
                regression_estimate_usd REAL,
                regression_model_name TEXT,
                agreement_ratio REAL,
                warnings_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_prediction_record(record: dict[str, Any]) -> int:
    """Persist a prediction run in SQLite and return the row ID."""
    init_db()
    ts = record.get("timestamp") or datetime.now(timezone.utc).isoformat()
    with _get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO prediction_history (
                timestamp, event_type, state, month_name, begin_time,
                magnitude, magnitude_type, begin_lat, begin_lon,
                inputs_json, model_name, model_version,
                predicted_class, predicted_label, prediction_score, score_type,
                threshold, regression_estimate_usd, regression_model_name,
                agreement_ratio, warnings_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                record["event_type"],
                record["state"],
                record["month_name"],
                int(record["begin_time"]),
                record.get("magnitude"),
                record.get("magnitude_type"),
                record.get("begin_lat"),
                record.get("begin_lon"),
                json.dumps(record["inputs"]),
                record["model_name"],
                record["model_version"],
                int(record["predicted_class"]),
                record["predicted_label"],
                record.get("prediction_score"),
                record["score_type"],
                float(record["threshold"]),
                record.get("regression_estimate_usd"),
                record.get("regression_model_name"),
                record.get("agreement_ratio"),
                json.dumps(record.get("warnings", [])),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_prediction_history(
    search: str | None = None,
    event_type: str | None = None,
    state: str | None = None,
    predicted_class: int | None = None,
    limit: int = 200,
) -> list[dict]:
    """Query stored prediction history with optional filters."""
    init_db()
    clauses = []
    params: list[Any] = []

    if search and search.strip():
        like = f"%{search.strip()}%"
        clauses.append("(event_type LIKE ? OR state LIKE ? OR model_name LIKE ? OR month_name LIKE ?)")
        params.extend([like, like, like, like])
    if event_type and event_type.strip():
        clauses.append("event_type = ?")
        params.append(event_type.strip())
    if state and state.strip():
        clauses.append("state = ?")
        params.append(state.strip().upper())
    if predicted_class is not None:
        clauses.append("predicted_class = ?")
        params.append(int(predicted_class))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT * FROM prediction_history
        {where_sql}
        ORDER BY id DESC
        LIMIT ?
    """
    params.append(int(limit))

    with _get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()

    results = []
    for row in rows:
        d = dict(row)
        d["inputs"] = json.loads(d.pop("inputs_json"))
        d["warnings"] = json.loads(d.pop("warnings_json"))
        results.append(d)
    return results


def delete_prediction_history(record_id: int | None = None) -> int:
    """Delete a specific history record by ID, or clear all records if record_id is None."""
    init_db()
    with _get_conn() as conn:
        if record_id is not None:
            cur = conn.execute("DELETE FROM prediction_history WHERE id = ?", (int(record_id),))
        else:
            cur = conn.execute("DELETE FROM prediction_history")
        conn.commit()
        return int(cur.rowcount)
