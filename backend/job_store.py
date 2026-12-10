"""Lightweight SQLite-backed job state manager with automatic TTL cleanup."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class JobStore:
    """Thread-safe SQLite store for async VeriStat analysis jobs."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        ttl_seconds: int = 3600,
    ) -> None:
        self.db_path = (
            Path(db_path)
            if db_path is not None
            else Path(tempfile.gettempdir()) / "veristat_jobs.db"
        )
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    updated_at_epoch REAL NOT NULL,
                    report_json TEXT,
                    error TEXT
                )
                """
            )
            conn.commit()

    def _purge_expired_unlocked(self, conn: sqlite3.Connection) -> int:
        cutoff = time.time() - self.ttl_seconds
        cur = conn.execute("DELETE FROM jobs WHERE updated_at_epoch < ?", (cutoff,))
        return int(cur.rowcount)

    def purge_expired(self) -> int:
        """Delete jobs older than ttl_seconds."""
        with self._lock, self._connect() as conn:
            deleted = self._purge_expired_unlocked(conn)
            conn.commit()
            return deleted

    def create_job(self, job_id: str) -> dict[str, Any]:
        """Insert a new queued job and purge expired records."""
        now_iso = datetime.now(UTC).isoformat()
        now_epoch = time.time()
        with self._lock, self._connect() as conn:
            self._purge_expired_unlocked(conn)
            conn.execute(
                """
                INSERT INTO jobs (job_id, status, created_at, updated_at, updated_at_epoch, report_json, error)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, "queued", now_iso, now_iso, now_epoch, None, None),
            )
            conn.commit()
        return {
            "job_id": job_id,
            "status": "queued",
            "created_at": now_iso,
            "updated_at": now_iso,
            "error": None,
            "report": None,
        }

    def update_status(
        self,
        job_id: str,
        status: str,
        report: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        """Update job lifecycle status, optional report JSON, or error message."""
        now_iso = datetime.now(UTC).isoformat()
        now_epoch = time.time()
        report_json = json.dumps(report, allow_nan=False) if report is not None else None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, updated_at = ?, updated_at_epoch = ?, report_json = ?, error = ?
                WHERE job_id = ?
                """,
                (status, now_iso, now_epoch, report_json, error, job_id),
            )
            conn.commit()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Fetch job state and decoded TruthReport payload if present."""
        with self._lock, self._connect() as conn:
            self._purge_expired_unlocked(conn)
            conn.commit()
            row = conn.execute(
                "SELECT job_id, status, created_at, updated_at, report_json, error FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()

        if row is None:
            return None

        report = json.loads(row["report_json"]) if row["report_json"] else None
        return {
            "job_id": row["job_id"],
            "status": row["status"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "error": row["error"],
            "report": report,
        }
