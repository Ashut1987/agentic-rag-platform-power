import math
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..config import load_settings

RETENTION_DAYS = 90
DEFAULT_DATABASE_PATH = ".state/request_metrics.sqlite3"


def _database_path(path: Optional[Path] = None) -> Path:
    if path is not None:
        return path
    return load_settings().telemetry_db_file


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    database_path = _database_path(path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def _parse_ts(value: Any) -> Optional[datetime]:
    """Parse an ISO timestamp for age comparisons (Milestone 11 #9).

    Lexicographic string comparison misorders mixed UTC offsets;
    parse to an aware datetime instead (naive assumed UTC).
    Unparseable values return None (treated as not-old: keep data).
    """
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _delete_older_than(connection: sqlite3.Connection, cutoff: datetime) -> int:
    rows = connection.execute("SELECT request_id, occurred_at FROM request_metrics").fetchall()
    old_ids = [
        row["request_id"]
        for row in rows
        if (parsed := _parse_ts(row["occurred_at"])) is not None and parsed < cutoff
    ]
    if not old_ids:
        return 0
    cursor = connection.executemany(
        "DELETE FROM request_metrics WHERE request_id = ?",
        [(request_id,) for request_id in old_ids],
    )
    return cursor.rowcount


def _prune(connection: sqlite3.Connection, retention_days: int = RETENTION_DAYS) -> int:
    cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
    return _delete_older_than(connection, cutoff)


def prune_metrics(path: Optional[Path] = None, retention_days: int = RETENTION_DAYS) -> int:
    """Delete telemetry rows older than the retention window; returns the count."""
    with closing(_connect(path)) as connection:
        deleted = _prune(connection, retention_days)
        connection.commit()
        return deleted


def _ensure_columns(connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(request_metrics)")}
    if columns and "tenant_id" not in columns:
        connection.execute("ALTER TABLE request_metrics ADD COLUMN tenant_id TEXT")
    if columns and "query_hash" not in columns:
        connection.execute("ALTER TABLE request_metrics ADD COLUMN query_hash TEXT")
    if columns and "tokens_in" not in columns:
        connection.execute("ALTER TABLE request_metrics ADD COLUMN tokens_in INTEGER")
    if columns and "tokens_out" not in columns:
        connection.execute("ALTER TABLE request_metrics ADD COLUMN tokens_out INTEGER")


def initialize_metrics_store(path: Optional[Path] = None) -> None:
    cutoff = datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)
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
                tenant_id TEXT,
                query_hash TEXT,
                tokens_in INTEGER,
                tokens_out INTEGER,
                rating TEXT CHECK (rating IS NULL OR rating IN ('up', 'down')),
                CHECK (critic_passed IS NULL OR critic_passed IN (0, 1))
            )
            """
        )
        _ensure_columns(connection)
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_metrics_occurred_at "
            "ON request_metrics(occurred_at)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_metrics_tenant ON request_metrics(tenant_id)"
        )
        _delete_older_than(connection, cutoff)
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
    *,
    tenant_id: Optional[str] = None,
    query_hash: Optional[str] = None,
    tokens_in: Optional[int] = None,
    tokens_out: Optional[int] = None,
) -> None:
    if not math.isfinite(latency_ms) or latency_ms < 0:
        raise ValueError("Request latency must be a finite non-negative number.")

    occurred_at = datetime.now(timezone.utc).isoformat()
    with closing(_connect(path)) as connection:
        _ensure_columns(connection)
        connection.execute(
            """
            INSERT INTO request_metrics (
                request_id, occurred_at, method, route, status_code, latency_ms,
                retrieved_chunks, citation_count, critic_passed, task_type, tenant_id,
                query_hash, tokens_in, tokens_out
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                tenant_id,
                query_hash,
                tokens_in,
                tokens_out,
            ),
        )
        connection.commit()


def record_rating(
    request_id: str,
    rating: str,
    path: Optional[Path] = None,
    *,
    tenant_id: Optional[str] = None,
) -> bool:
    if rating not in {"up", "down"}:
        raise ValueError("Rating must be 'up' or 'down'.")

    with closing(_connect(path)) as connection:
        _ensure_columns(connection)
        cursor = connection.execute(
            """
            UPDATE request_metrics
            SET rating = ?
            WHERE request_id = ? AND route = '/api/v1/query'
              AND (? IS NULL OR tenant_id IS ?)
            """,
            (rating, request_id, tenant_id, tenant_id),
        )
        connection.commit()
        return cursor.rowcount == 1


def token_usage_today(
    tenant_id: Optional[str],
    path: Optional[Path] = None,
    *,
    day: Optional[str] = None,
) -> Dict[str, object]:
    """Reported token usage for one tenant on one UTC day (Milestone 6 #5b).

    `known_tokens` sums only rows where the endpoint reported usage;
    `unmeasured_requests` counts rows with no reported usage at all.
    Unmeasured rows are surfaced explicitly — they are never silently
    presented as measured zeros in the aggregates above either.
    """
    day_str = day or datetime.now(timezone.utc).date().isoformat()
    if not tenant_id:
        return {
            "day": day_str,
            "known_tokens": 0,
            "unmeasured_requests": 0,
            "requests": 0,
        }
    with closing(_connect(path)) as connection:
        _ensure_columns(connection)
        row = connection.execute(
            """
            SELECT COUNT(*) AS requests,
                   COALESCE(SUM(CASE
                        WHEN tokens_in IS NOT NULL OR tokens_out IS NOT NULL
                        THEN COALESCE(tokens_in, 0) + COALESCE(tokens_out, 0)
                        ELSE 0 END), 0) AS known_tokens,
                   COALESCE(SUM(tokens_in IS NULL AND tokens_out IS NULL), 0) AS unmeasured
            FROM request_metrics
            WHERE tenant_id = ? AND substr(occurred_at, 1, 10) = ?
            """,
            (tenant_id, day_str),
        ).fetchone()
    return {
        "day": day_str,
        "known_tokens": int(row["known_tokens"]),
        "unmeasured_requests": int(row["unmeasured"]),
        "requests": int(row["requests"]),
    }


def evaluate_token_budget(
    known_tokens: int, unmeasured_requests: int, cap: int
) -> Tuple[bool, str]:
    """Soft-cap decision: block only on *reported* usage reaching the cap.

    Unmeasured usage cannot block (the endpoint gave us nothing to
    count), but it is reported in the reason so operators can see the
    cap is operating partially blind on that deployment.
    """
    if cap <= 0:
        return True, "disabled"
    if known_tokens >= cap:
        return False, "exceeded"
    if unmeasured_requests:
        return True, "unmeasured_present"
    return True, "within_cap"


def check_tenant_token_budget(
    tenant_id: Optional[str],
    cap: int,
    path: Optional[Path] = None,
) -> Dict[str, object]:
    usage = token_usage_today(tenant_id, path)
    allowed, reason = evaluate_token_budget(
        int(usage["known_tokens"]), int(usage["unmeasured_requests"]), cap
    )
    return {**usage, "cap": cap, "allowed": allowed, "reason": reason}


def read_dashboard_metrics(
    days: int = 7,
    limit: int = 100,
    path: Optional[Path] = None,
    *,
    tenant_id: Optional[str] = None,
) -> dict:
    if not 1 <= days <= RETENTION_DAYS:
        raise ValueError(f"days must be between 1 and {RETENTION_DAYS}.")
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500.")

    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with closing(_connect(path)) as connection:
        _ensure_columns(connection)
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
                   COALESCE(SUM(rating = 'down'), 0) AS negative,
                   COALESCE(SUM(tokens_in), 0) AS tokens_in,
                   COALESCE(SUM(tokens_out), 0) AS tokens_out,
                   COALESCE(SUM(tokens_in IS NOT NULL OR tokens_out IS NOT NULL), 0) AS measured
            FROM request_metrics
            WHERE occurred_at >= ? AND (? IS NULL OR tenant_id IS ?)
            """,
            (cutoff, tenant_id, tenant_id),
        ).fetchone()
        repeat_row = connection.execute(
            "SELECT COUNT(*) AS hashed, COUNT(DISTINCT query_hash) AS distinct_hashes"
            " FROM request_metrics"
            " WHERE occurred_at >= ? AND (? IS NULL OR tenant_id IS ?)"
            " AND query_hash IS NOT NULL",
            (cutoff, tenant_id, tenant_id),
        ).fetchone()
        latencies = [
            row[0]
            for row in connection.execute(
                "SELECT latency_ms FROM request_metrics"
                " WHERE occurred_at >= ? AND (? IS NULL OR tenant_id IS ?)",
                (cutoff, tenant_id, tenant_id),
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
            WHERE occurred_at >= ? AND (? IS NULL OR tenant_id IS ?)
            GROUP BY substr(occurred_at, 1, 10)
            ORDER BY date
            """,
            (cutoff, tenant_id, tenant_id),
        ).fetchall()
        by_task_rows = connection.execute(
            """
            SELECT COALESCE(task_type, 'unclassified') AS task_type,
                   COUNT(*) AS requests,
                   COALESCE(SUM(status_code >= 400), 0) AS errors,
                   COALESCE(SUM(tokens_in), 0) AS tokens_in,
                   COALESCE(SUM(tokens_out), 0) AS tokens_out,
                   COALESCE(SUM(tokens_in IS NULL AND tokens_out IS NULL), 0) AS unmeasured,
                   AVG(latency_ms) AS avg_latency
            FROM request_metrics
            WHERE occurred_at >= ? AND (? IS NULL OR tenant_id IS ?)
            GROUP BY COALESCE(task_type, 'unclassified')
            ORDER BY requests DESC
            """,
            (cutoff, tenant_id, tenant_id),
        ).fetchall()
        recent_rows = connection.execute(
            """
            SELECT request_id, occurred_at, method, route, status_code, latency_ms,
                   retrieved_chunks, citation_count, critic_passed, task_type, rating, tenant_id,
                   query_hash, tokens_in, tokens_out
            FROM request_metrics
            WHERE occurred_at >= ? AND (? IS NULL OR tenant_id IS ?)
            ORDER BY occurred_at DESC
            LIMIT ?
            """,
            (cutoff, tenant_id, tenant_id, limit),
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
        "repeat_query_rate_pct": (
            round((1 - repeat_row["distinct_hashes"] / repeat_row["hashed"]) * 100, 1)
            if repeat_row["hashed"]
            else None
        ),
        "total_tokens_in": agg["tokens_in"],
        "total_tokens_out": agg["tokens_out"],
        "avg_tokens_per_request": (
            round((agg["tokens_in"] + agg["tokens_out"]) / agg["total"], 1) if agg["total"] else 0.0
        ),
        # Usage completeness (R5): share of calls whose endpoint
        # reported token usage. Soft token budgets only ever see the
        # measured subset — this ratio makes the blind spot visible.
        "calls_with_usage": agg["measured"],
        "total_calls": agg["total"],
        "completeness_ratio": (round(agg["measured"] / agg["total"], 4) if agg["total"] else None),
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
            "tenant_id": row["tenant_id"],
            "query_hash": row["query_hash"],
            "tokens_in": row["tokens_in"],
            "tokens_out": row["tokens_out"],
        }
        for row in recent_rows
    ]

    return {
        "summary": summary,
        "daily": [dict(row) for row in daily_rows],
        "by_task_type": [
            {
                "task_type": row["task_type"],
                "requests": row["requests"],
                "errors": row["errors"],
                "tokens_in": row["tokens_in"],
                "tokens_out": row["tokens_out"],
                "total_tokens": row["tokens_in"] + row["tokens_out"],
                "unmeasured_requests": row["unmeasured"],
                "calls_with_usage": row["requests"] - row["unmeasured"],
                "total_calls": row["requests"],
                "completeness_ratio": (
                    round((row["requests"] - row["unmeasured"]) / row["requests"], 4)
                    if row["requests"]
                    else None
                ),
                "avg_latency_ms": round(row["avg_latency"], 1)
                if row["avg_latency"] is not None
                else 0.0,
            }
            for row in by_task_rows
        ],
        "recent_requests": recent_requests,
    }
