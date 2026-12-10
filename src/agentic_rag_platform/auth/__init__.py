"""Authentication: app-DB store, Argon2 passwords, JWT/API-key principals.

Deployment auth modes (``AUTH_MODE``): disabled | local | oidc | api_key | hybrid.
"""

from .passwords import hash_password, needs_rehash, verify_password
from .service import AuthService, Principal
from .store import AppDbStore

__all__ = [
    "AppDbStore",
    "AuthService",
    "Principal",
    "hash_password",
    "needs_rehash",
    "verify_password",
]
