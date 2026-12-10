"""Password hashing with Argon2id (POC/accelerator local auth).

Passwords are never stored or logged in plaintext. The hasher parameters
follow the OWASP Argon2id recommendation (memory-hard, parallel).
"""

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

_hasher = PasswordHasher(time_cost=3, memory_cost=64 * 1024, parallelism=2)


def hash_password(password: str) -> str:
    if not password:
        raise ValueError("Password must not be empty.")
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _hasher.verify(password_hash, password)
    except (VerificationError, ValueError):
        return False


def needs_rehash(password_hash: str) -> bool:
    try:
        return _hasher.check_needs_rehash(password_hash)
    except Exception:  # noqa: BLE001 - malformed stored hash
        return True
