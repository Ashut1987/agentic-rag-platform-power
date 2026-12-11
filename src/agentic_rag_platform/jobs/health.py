"""Health alert hooks (Milestone 8 #6).

Minimal, deterministic detectors over worker/scheduler state:
expired-lease reclaim spikes, stalled running jobs (past lease
expiry plus a grace window, no heartbeat), and scheduled runs that
succeeded with zero output. Emission is a structured warning log
plus an optional webhook POST (`ALERT_WEBHOOK_URL`) carrying event
metadata only. Webhook failures are logged and swallowed — alerting
must never block job execution. No paging-product integration.
"""

import json
import logging
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlertEvent:
    kind: str
    detail: Dict[str, Any] = field(default_factory=dict)
    job_id: Optional[str] = None
    schedule_name: Optional[str] = None
    occurred_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def as_payload(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "occurred_at": self.occurred_at.isoformat(),
            "job_id": self.job_id,
            "schedule_name": self.schedule_name,
            "detail": self.detail,
        }


def lease_spike_alert(
    reclaimed: int, threshold: int, *, now: Optional[datetime] = None
) -> Optional[AlertEvent]:
    """Alert when one reap pass reclaims >= threshold expired leases."""
    if threshold <= 0 or reclaimed < threshold:
        return None
    return AlertEvent(
        kind="lease_reclaim_spike",
        detail={"reclaimed": reclaimed, "threshold": threshold},
        occurred_at=now or datetime.now(timezone.utc),
    )


def stall_alerts(stalled_rows: List[Dict[str, Any]], *, now: datetime) -> List[AlertEvent]:
    """One alert per running job past lease expiry (+ grace, applied by query)."""
    return [
        AlertEvent(
            kind="stall",
            detail={"lease_expires_at": row.get("lease_expires_at")},
            job_id=row.get("job_id"),
            occurred_at=now,
        )
        for row in stalled_rows
    ]


def is_zero_output(result: Optional[Dict[str, Any]]) -> bool:
    """True when a succeeded job produced no usable result artifact.

    Judged on the serialized TaskResponse: missing/empty result, or an
    inner result whose answer/output text is empty. Warnings-only or
    error-carrying results with real content are not zero-output.
    """
    if not result:
        return True
    inner = result.get("result")
    if not isinstance(inner, dict) or not inner:
        return True
    for key in ("answer", "output", "text", "summary"):
        if key in inner:
            value = inner[key]
            return value is None or (isinstance(value, str) and not value.strip())
    return False


def zero_output_alert(
    schedule: Any, job_id: str, result: Optional[Dict[str, Any]], *, now: datetime
) -> Optional[AlertEvent]:
    """Alert when a schedule flagged expect_output produced nothing."""
    if schedule is None or not getattr(schedule, "expect_output", False):
        return None
    if not is_zero_output(result):
        return None
    return AlertEvent(
        kind="zero_output",
        detail={"schedule": schedule.name},
        job_id=job_id,
        schedule_name=schedule.name,
        occurred_at=now,
    )


def emit_alert(alert: AlertEvent, webhook_url: str = "") -> None:
    """Log structured warning and optionally POST metadata to a webhook.

    Never raises: webhook failures are logged and swallowed.
    """
    payload = alert.as_payload()
    logger.warning("health_alert kind=%s %s", alert.kind, json.dumps(payload, default=str))
    if not webhook_url:
        return
    if not webhook_url.startswith(("http://", "https://")):
        logger.warning("alert webhook URL scheme not http/https; skipping POST.")
        return
    try:
        request = urllib.request.Request(
            webhook_url,
            data=json.dumps(payload, default=str).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=3) as response:  # nosec B310 - operator webhook URL, scheme-guarded above
            response.read(64)
    except Exception as error:  # noqa: BLE001 - alerting must never block work
        logger.warning("alert webhook failed (%s).", type(error).__name__)
