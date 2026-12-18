"""Cryptographic helpers for password hashing, API keys, and session tokens."""
from __future__ import annotations

import hashlib  # noqa: E401
import hmac
import os
import secrets

_N, _R, _P = 16384, 8, 1

def hash_password(password: str) -> str:
    """Hash a password using stdlib scrypt with a random 16-byte salt."""
    salt = os.urandom(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${salt.hex()}${dk.hex()}"

def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    parts = stored_hash.split("$") if stored_hash else []
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt, expected = bytes.fromhex(parts[4]), bytes.fromhex(parts[5])
        if n <= 0 or r <= 0 or p <= 0 or not salt or not expected:
            return False
        actual = hashlib.scrypt(
            password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=len(expected)
        )
    except ValueError:
        return False
    return hmac.compare_digest(actual, expected)

def sha256_hex(value: str) -> str:
    """Return the lowercase SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def constant_time_equals(a: str, b: str) -> bool:
    """Compare two strings in constant time."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))

def generate_api_key() -> tuple[str, str, str]:
    """Generate a new API key returning (plaintext_key, key_prefix, key_hash)."""
    key = f"sk-colab-{secrets.token_urlsafe(32)}"
    return key, key[:16], sha256_hex(key)

def generate_session_token() -> tuple[str, str]:
    """Generate a new session token returning (raw_token, token_hash)."""
    raw = secrets.token_urlsafe(32)
    return raw, sha256_hex(raw)
