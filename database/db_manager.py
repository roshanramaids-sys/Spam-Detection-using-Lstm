"""SQLite database manager for SENTINEL AI prediction history and feedback."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config.settings import DB_PATH, SCHEMA_PATH


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DatabaseManager:
    """Manages local SQLite storage for predictions and user feedback."""

    def __init__(self, db_path: Path = DB_PATH, schema_path: Path = SCHEMA_PATH) -> None:
        self.db_path = Path(db_path)
        self.schema_path = Path(schema_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Initialize database tables from schema.sql."""
        schema_sql = self.schema_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(schema_sql)

    @staticmethod
    def _build_preview(message_text: str, privacy_mode: bool = False) -> str:
        collapsed = " ".join(message_text.split())
        if privacy_mode:
            if len(collapsed) <= 24:
                return "[REDACTED]"
            return f"{collapsed[:12]}...{collapsed[-6:]} [REDACTED]"
        return collapsed[:160] + ("..." if len(collapsed) > 160 else "")

    def save_prediction(
        self,
        message_text: str,
        prediction: str,
        raw_probability: float,
        confidence: float,
        risk_level: str,
        risk_indicators: list[str],
        char_count: int,
        word_count: int,
        processing_ms: float,
        source: str = "live",
        privacy_mode: bool = False,
    ) -> int:
        """Persist a prediction record and return its row ID."""
        stored_text = self._build_preview(message_text, privacy_mode=True) if privacy_mode else message_text
        preview = self._build_preview(message_text, privacy_mode=privacy_mode)
        indicators_json = json.dumps(risk_indicators)
        now_iso = _utc_now_iso()

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    message_text, message_preview, prediction, raw_probability,
                    confidence, risk_level, risk_indicators, char_count,
                    word_count, processing_ms, source, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stored_text,
                    preview,
                    prediction,
                    float(raw_probability),
                    float(confidence),
                    risk_level,
                    indicators_json,
                    int(char_count),
                    int(word_count),
                    float(processing_ms),
                    source,
                    now_iso,
                ),
            )
            return int(cursor.lastrowid)

    def get_predictions(
        self,
        search: str | None = None,
        prediction_filter: str | None = None,
        limit: int = 500,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query prediction history with optional search and label filter."""
        clauses: list[str] = []
        params: list[Any] = []

        if search and search.strip():
            term = f"%{search.strip()}%"
            clauses.append("(message_text LIKE ? OR message_preview LIKE ? OR risk_indicators LIKE ?)")
            params.extend([term, term, term])

        if prediction_filter and prediction_filter != "ALL":
            clauses.append("prediction = ?")
            params.append(prediction_filter)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM predictions
            {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
        """
        params.extend([int(limit), int(offset)])

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["risk_indicators"] = json.loads(item["risk_indicators"])
            except (json.JSONDecodeError, TypeError):
                item["risk_indicators"] = []
            results.append(item)
        return results

    def get_all_predictions_for_analytics(self) -> list[dict[str, Any]]:
        """Return all stored prediction records ordered chronologically."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY created_at ASC, id ASC"
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["risk_indicators"] = json.loads(item["risk_indicators"])
            except (json.JSONDecodeError, TypeError):
                item["risk_indicators"] = []
            results.append(item)
        return results

    def delete_prediction(self, record_id: int) -> bool:
        """Delete a single prediction record by ID."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM predictions WHERE id = ?", (int(record_id),))
            return cursor.rowcount > 0

    def clear_all_predictions(self) -> int:
        """Delete all prediction records and return deleted count."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM predictions")
            return int(cursor.rowcount)

    def record_feedback(
        self,
        prediction_id: int,
        corrected_label: str,
        notes: str = "",
    ) -> bool:
        """Store user correction for an existing prediction without auto-retraining."""
        if corrected_label not in ("SPAM", "HAM"):
            raise ValueError("corrected_label must be 'SPAM' or 'HAM'")

        now_iso = _utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, message_text, prediction FROM predictions WHERE id = ?",
                (int(prediction_id),),
            ).fetchone()
            if row is None:
                return False

            conn.execute(
                """
                UPDATE predictions
                SET user_feedback = ?, feedback_timestamp = ?
                WHERE id = ?
                """,
                (corrected_label, now_iso, int(prediction_id)),
            )
            conn.execute(
                """
                INSERT INTO feedback_log (
                    prediction_id, message_text, original_prediction,
                    corrected_label, notes, exported, created_at
                )
                VALUES (?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    int(prediction_id),
                    row["message_text"],
                    row["prediction"],
                    corrected_label,
                    notes.strip(),
                    now_iso,
                ),
            )
            return True

    def get_feedback_records(self, only_unexported: bool = False) -> list[dict[str, Any]]:
        """Retrieve user feedback records."""
        sql = "SELECT * FROM feedback_log"
        if only_unexported:
            sql += " WHERE exported = 0"
        sql += " ORDER BY created_at DESC, id DESC"
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
        return [dict(row) for row in rows]

    def mark_feedback_exported(self, ids: list[int]) -> None:
        """Mark feedback records as exported for controlled offline review."""
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE feedback_log SET exported = 1 WHERE id IN ({placeholders})",
                [int(i) for i in ids],
            )

    def export_history_csv(self) -> str:
        """Export prediction history as a CSV string."""
        records = self.get_predictions(limit=10000, offset=0)
        output = io.StringIO()
        fieldnames = [
            "id",
            "created_at",
            "prediction",
            "raw_probability",
            "confidence",
            "risk_level",
            "risk_indicators",
            "char_count",
            "word_count",
            "processing_ms",
            "user_feedback",
            "source",
            "message_text",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row = {k: rec.get(k, "") for k in fieldnames}
            row["risk_indicators"] = "; ".join(rec.get("risk_indicators", []))
            writer.writerow(row)
        return output.getvalue()

    def export_feedback_csv(self) -> str:
        """Export user feedback corrections as a CSV string for offline validation."""
        records = self.get_feedback_records(only_unexported=False)
        output = io.StringIO()
        fieldnames = [
            "id",
            "prediction_id",
            "created_at",
            "original_prediction",
            "corrected_label",
            "notes",
            "exported",
            "message_text",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k, "") for k in fieldnames})
        return output.getvalue()
