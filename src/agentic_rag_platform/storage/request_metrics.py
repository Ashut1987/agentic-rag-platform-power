import math
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

RETENTION_DAYS = 90
DEFAULT_DATABASE_PATH = ".state/request_metrics.sqlite3"


def _database_path(path: Optional[Path] = None) -> Path:
    if path is not None:
        return path
    return Path(os.getenv("TELEMETRY_DB_FILE", DEFAULT_DATABASE_PATH)).expanduser()


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    database_path = _database_path(path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def _prune(connection: sqlite3.Connection, retention_days: int = RETENTION_DAYS) -> int:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
    cursor = connection.execute("DELETE FROM request_metrics WHERE occurred_at < ?", (cutoff,))
    return cursor.rowcount


def prune_metrics(path: Optional[Path] = None, retention_days: int = RETENTION_DAYS) -> int:
    """Delete telemetry rows older than the retention window; returns the count."""
    with closing(_connect(path)) as connection:
        deleted = _prune(connection, retention_days)
        connection.commit()
        return deleted


def initialize_metrics_store(path: Optional[Path] = None) -> None:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)).isoformat()
    with closing(_connect(path)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS request_metrics (
                request_id TEXT PRIMARY KEY,
                occurred_at TEXT NOT NULL,
                method TEXT NOT NULL,
                route TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                retrieved_chunks INTEGER,
                citation_count INTEGER,
                critic_passed INTEGER,
                task_type TEXT,
                rating TEXT CHECK (rating IS NULL OR rating IN ('up', 'down')),
                CHECK (critic_passed IS NULL OR critic_passed IN (0, 1))
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_metrics_occurred_at "
            "ON request_metrics(occurred_at)"
        )
        connection.execute("DELETE FROM request_metrics WHERE occurred_at < ?", (cutoff,))
        connection.commit()


def record_request(
    request_id: str,
    method: str,
    route: str,
    status_code: int,
    latency_ms: float,
    retrieved_chunks: Optional[int] = None,
    citation_count: Optional[int] = None,
    critic_passed: Optional[bool] = None,
    task_type: Optional[str] = None,
    path: Optional[Path] = None,
) -> None:
    if not math.isfinite(latency_ms) or latency_ms < 0:
        raise ValueError("Request latency must be a finite non-negative number.")

    occurred_at = datetime.now(timezone.utc).isoformat()
    with closing(_connect(path)) as connection:
        connection.execute(
            """
            INSERT INTO request_metrics (
                request_id, occurred_at, method, route, status_code, latency_ms,
                retrieved_chunks, citation_count, critic_passed, task_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                occurred_at,
                method,
                route,
                status_code,
                latency_ms,
                retrieved_chunks,
                citation_count,
                None if critic_passed is None else int(critic_passed),
                task_type,
            ),
        )
        connection.commit()


def record_rating(request_id: str, rating: str, path: Optional[Path] = None) -> bool:
    if rating not in {"up", "down"}:
        raise ValueError("Rating must be 'up' or 'down'.")

    with closing(_connect(path)) as connection:
        cursor = connection.execute(
            """
            UPDATE request_metrics
            SET rating = ?
            WHERE request_id = ? AND route = '/api/v1/query'
            """,
            (rating, request_id),
        )
        connection.commit()
        return cursor.rowcount == 1


def read_dashboard_metrics(days: int = 7, limit: int = 100, path: Optional[Path] = None) -> dict:
    if not 1 <= days <= RETENTION_DAYS:
        raise ValueError(f"days must be between 1 and {RETENTION_DAYS}.")
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500.")

    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with closing(_connect(path)) as connection:
        agg = connection.execute(
            """
            SELECT COUNT(*) AS total,
                   COALESCE(SUM(status_code >= 400), 0) AS errors,
                   AVG(latency_ms) AS avg_latency,
                   COALESCE(SUM(critic_passed = 0), 0) AS critic_rejections,
                   COALESCE(SUM(critic_passed = 1), 0) AS critic_passed_count,
                   COUNT(critic_passed) AS critic_scored,
                   AVG(retrieved_chunks) AS avg_retrieved,
                   AVG(citation_count) AS avg_citations,
                   COALESCE(SUM(rating = 'up'), 0) AS positive,
                   COALESCE(SUM(rating = 'down'), 0) AS negative
            FROM request_metrics
            WHERE occurred_at >= ?
            """,
            (cutoff,),
        ).fetchone()
        latencies = [
            row[0]
            for row in connection.execute(
                "SELECT latency_ms FROM request_metrics WHERE occurred_at >= ?",
                (cutoff,),
            ).fetchall()
        ]
        daily_rows = connection.execute(
            """
            SELECT substr(occurred_at, 1, 10) AS date,
                   COUNT(*) AS requests,
                   COALESCE(SUM(status_code >= 400), 0) AS errors,
                   COALESCE(SUM(critic_passed = 0), 0) AS critic_rejections,
                   COALESCE(SUM(rating = 'up'), 0) AS positive_feedback,
                   COALESCE(SUM(rating = 'down'), 0) AS negative_feedback
            FROM request_metrics
            WHERE occurred_at >= ?
            GROUP BY substr(occurred_at, 1, 10)
            ORDER BY date
            """,
            (cutoff,),
        ).fetchall()
        recent_rows = connection.execute(
            """
            SELECT request_id, occurred_at, method, route, status_code, latency_ms,
                   retrieved_chunks, citation_count, critic_passed, task_type, rating
            FROM request_metrics
            WHERE occurred_at >= ?
            ORDER BY occurred_at DESC
            LIMIT ?
            """,
            (cutoff, limit),
        ).fetchall()

    sorted_latencies = sorted(latencies)
    p95_latency = (
        sorted_latencies[max(0, math.ceil(len(sorted_latencies) * 0.95) - 1)]
        if sorted_latencies
        else 0.0
    )
    summary = {
        "period_days": days,
        "total_requests": agg["total"],
        "error_count": agg["errors"],
        "average_latency_ms": round(agg["avg_latency"], 1)
        if agg["avg_latency"] is not None
        else 0.0,
        "p95_latency_ms": round(p95_latency, 1),
        "critic_rejections": agg["critic_rejections"],
        "critic_pass_rate_pct": (
            round(agg["critic_passed_count"] * 100 / agg["critic_scored"], 1)
            if agg["critic_scored"]
            else None
        ),
        "average_retrieved_chunks": (
            round(agg["avg_retrieved"], 1) if agg["avg_retrieved"] is not None else 0.0
        ),
        "average_citations": (
            round(agg["avg_citations"], 1) if agg["avg_citations"] is not None else 0.0
        ),
        "positive_feedback": agg["positive"],
        "negative_feedback": agg["negative"],
    }

    recent_requests = [
        {
            "request_id": row["request_id"],
            "occurred_at": row["occurred_at"],
            "method": row["method"],
            "route": row["route"],
            "status_code": row["status_code"],
            "latency_ms": round(row["latency_ms"], 1),
            "retrieved_chunks": row["retrieved_chunks"],
            "citation_count": row["citation_count"],
            "critic_passed": (None if row["critic_passed"] is None else bool(row["critic_passed"])),
            "task_type": row["task_type"],
            "rating": row["rating"],
        }
        for row in recent_rows
    ]

    return {
        "summary": summary,
        "daily": [dict(row) for row in daily_rows],
        "recent_requests": recent_requests,
    }
