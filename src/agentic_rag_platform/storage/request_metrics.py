import math
import os
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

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
        rows = connection.execute(
            """
            SELECT request_id, occurred_at, method, route, status_code, latency_ms,
                   retrieved_chunks, citation_count, critic_passed, task_type, rating
            FROM request_metrics
            WHERE occurred_at >= ?
            ORDER BY occurred_at DESC
            """,
            (cutoff,),
        ).fetchall()

    events = [dict(row) for row in rows]
    latencies = [event["latency_ms"] for event in events]
    sorted_latencies = sorted(latencies)
    p95_latency = (
        sorted_latencies[max(0, math.ceil(len(sorted_latencies) * 0.95) - 1)]
        if sorted_latencies
        else 0.0
    )
    scored_events = [event for event in events if event["critic_passed"] is not None]
    retrieval_counts = [
        event["retrieved_chunks"] for event in events if event["retrieved_chunks"] is not None
    ]
    citation_counts = [
        event["citation_count"] for event in events if event["citation_count"] is not None
    ]

    daily: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "date": "",
            "requests": 0,
            "errors": 0,
            "critic_rejections": 0,
            "positive_feedback": 0,
            "negative_feedback": 0,
        }
    )
    for event in events:
        date = event["occurred_at"][:10]
        day = daily[date]
        day["date"] = date
        day["requests"] += 1
        day["errors"] += int(event["status_code"] >= 400)
        day["critic_rejections"] += int(event["critic_passed"] == 0)
        day["positive_feedback"] += int(event["rating"] == "up")
        day["negative_feedback"] += int(event["rating"] == "down")

    summary = {
        "period_days": days,
        "total_requests": len(events),
        "error_count": sum(event["status_code"] >= 400 for event in events),
        "average_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "p95_latency_ms": round(p95_latency, 1),
        "critic_rejections": sum(event["critic_passed"] == 0 for event in events),
        "critic_pass_rate_pct": (
            round(
                sum(event["critic_passed"] == 1 for event in scored_events)
                * 100
                / len(scored_events),
                1,
            )
            if scored_events
            else None
        ),
        "average_retrieved_chunks": (
            round(sum(retrieval_counts) / len(retrieval_counts), 1) if retrieval_counts else 0.0
        ),
        "average_citations": (
            round(sum(citation_counts) / len(citation_counts), 1) if citation_counts else 0.0
        ),
        "positive_feedback": sum(event["rating"] == "up" for event in events),
        "negative_feedback": sum(event["rating"] == "down" for event in events),
    }

    recent_requests = [
        {
            "request_id": event["request_id"],
            "occurred_at": event["occurred_at"],
            "method": event["method"],
            "route": event["route"],
            "status_code": event["status_code"],
            "latency_ms": round(event["latency_ms"], 1),
            "retrieved_chunks": event["retrieved_chunks"],
            "citation_count": event["citation_count"],
            "critic_passed": (
                None if event["critic_passed"] is None else bool(event["critic_passed"])
            ),
            "task_type": event["task_type"],
            "rating": event["rating"],
        }
        for event in events[:limit]
    ]

    return {
        "summary": summary,
        "daily": sorted(daily.values(), key=lambda day: day["date"]),
        "recent_requests": recent_requests,
    }
