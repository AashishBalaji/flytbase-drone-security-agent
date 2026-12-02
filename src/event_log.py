"""SQLite-backed event log. Every detection (alert or not) is persisted
here, which is both the audit trail and the ground truth the test suite
and query interface read from."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from src.models import LogEntry

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "events.db"


class EventLog:
    def __init__(self, db_path: Path = DB_PATH, reset: bool = False) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        if reset and db_path.exists():
            db_path.unlink()
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                frame_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                zone TEXT NOT NULL,
                object_type TEXT NOT NULL,
                caption TEXT NOT NULL,
                confidence REAL NOT NULL,
                is_alert INTEGER NOT NULL,
                rule_name TEXT,
                reasoning_trace TEXT,
                severity TEXT
            )
            """
        )
        self.conn.commit()

    def insert(self, entry: LogEntry) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO events
            (frame_id, timestamp, zone, object_type, caption, confidence,
             is_alert, rule_name, reasoning_trace, severity)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.frame_id, entry.timestamp.isoformat(), entry.zone,
                entry.object_type, entry.caption, entry.confidence,
                int(entry.is_alert), entry.rule_name, entry.reasoning_trace,
                entry.severity,
            ),
        )
        self.conn.commit()

    def all_entries(self) -> list[LogEntry]:
        rows = self.conn.execute("SELECT * FROM events ORDER BY timestamp").fetchall()
        return [self._row_to_entry(r) for r in rows]

    def by_object_type(self, object_type: str) -> list[LogEntry]:
        rows = self.conn.execute(
            "SELECT * FROM events WHERE object_type = ? ORDER BY timestamp", (object_type,)
        ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def after(self, timestamp: datetime) -> list[LogEntry]:
        rows = self.conn.execute(
            "SELECT * FROM events WHERE timestamp >= ? ORDER BY timestamp", (timestamp.isoformat(),)
        ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def alerts(self) -> list[LogEntry]:
        rows = self.conn.execute(
            "SELECT * FROM events WHERE is_alert = 1 ORDER BY timestamp"
        ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    @staticmethod
    def _row_to_entry(row) -> LogEntry:
        return LogEntry(
            frame_id=row[0], timestamp=row[1], zone=row[2], object_type=row[3],
            caption=row[4], confidence=row[5], is_alert=bool(row[6]),
            rule_name=row[7], reasoning_trace=row[8], severity=row[9],
        )
