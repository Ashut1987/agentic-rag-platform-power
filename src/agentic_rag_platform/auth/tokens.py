"""Minimal HS256 JWT access tokens (stdlib only).

Access tokens are short-lived (30 min default) and carry just the user
identity; tenant selection happens per-request (X-Tenant-Id header or
the user's single membership) so membership changes take effect without
waiting for token expiry. Refresh tokens are opaque, hashed at rest,
rotated on every use, and revocable (see store.refresh_sessions).
"""

import base64
import hashlib
import hmac
import json
import time
from typing import Any, Dict


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def create_access_token(user_id: str, secret: str, *, expires_minutes: int = 30) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    now = int(time.time())
    payload = {"sub": user_id, "type": "access", "iat": now, "exp": now + expires_minutes * 60}
    signing_input = ".".join(
        [
            _b64encode(json.dumps(header, separators=(",", ":")).encode()),
            _b64encode(json.dumps(payload, separators=(",", ":")).encode()),
        ]
    )
    # codeql[py/weak-sensitive-data-hashing] HMAC-SHA256 is the JWT HS256 standard.
    signature = hmac.new(
        secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256
    ).digest()
    return f"{signing_input}.{_b64encode(signature)}"


def verify_access_token(token: str, secret: str) -> Dict[str, Any]:
    """Return claims or raise ValueError with a generic message."""
    try:
        header_segment, payload_segment, signature_segment = token.split(".")
        signing_input = f"{header_segment}.{payload_segment}"
        # HMAC-SHA256 is the JWT HS256 standard, not password hashing.
        expected = hmac.new(
            secret.encode("utf-8"),
            signing_input.encode("ascii"),
            hashlib.sha256,  # codeql[py/weak-sensitive-data-hashing]
        ).digest()
        provided = _b64decode(signature_segment)
        if not hmac.compare_digest(expected, provided):
            raise ValueError("Invalid token.")
        header = json.loads(_b64decode(header_segment))
        if header.get("alg") != "HS256":
            raise ValueError("Invalid token.")
        payload = json.loads(_b64decode(payload_segment))
    except Exception as error:
        raise ValueError("Invalid token.") from error
    if payload.get("type") != "access" or int(payload.get("exp", 0)) <= int(time.time()):
        raise ValueError("Token expired or invalid.")
    return payload
