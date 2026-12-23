"""Lightweight, stdlib-only authentication & role-based session service.

Provides salted PBKDF2-SHA256 password hashing and HMAC-SHA256 signed HTTP-only
session cookies for both standard users ('user') and administrators ('admin').
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any, Literal, Optional

from fastapi import Request, Response

from app.config import get_settings

UserRole = Literal["user", "admin"]

PBKDF2_ITERATIONS = 120_000


def hash_password(password: str, salt: Optional[str] = None) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with random salt."""
    actual_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        actual_salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${actual_salt}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash in constant time."""
    try:
        scheme, iter_str, salt, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        actual_digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations,
        )
        return hmac.compare_digest(actual_digest.hex(), expected_hex)
    except Exception:
        return False


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def create_session_token(user: dict[str, Any]) -> str:
    """Create a signed session cookie token."""
    settings = get_settings()
    exp = int(time.time()) + (settings.auth_session_hours * 3600)
    payload = {
        "email": user["email"],
        "name": user["name"],
        "role": user["role"],
        "location": user.get("location") or "India",
        "exp": exp,
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(
        settings.auth_secret_key.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def verify_session_token(token: Optional[str]) -> Optional[dict[str, Any]]:
    """Verify signature and expiration of a session token; return payload or None."""
    if not token or "." not in token:
        return None
    settings = get_settings()
    try:
        payload_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(
            settings.auth_secret_key.encode("utf-8"),
            payload_b64.encode("ascii"),
            hashlib.sha256,
        ).digest()
        if not hmac.compare_digest(_b64url_encode(expected_sig), sig_b64):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        if payload.get("role") not in ("user", "admin"):
            return None
        return payload
    except Exception:
        return None


def get_current_user(request: Request) -> Optional[dict[str, Any]]:
    """Extract and verify authenticated user from HTTP-only session cookie."""
    settings = get_settings()
    token = request.cookies.get(settings.auth_cookie_name)
    return verify_session_token(token)


def set_session_cookie(response: Response, user: dict[str, Any]) -> None:
    """Attach signed HTTP-only session cookie to response."""
    settings = get_settings()
    token = create_session_token(user)
    response.set_cookie(
        key=settings.auth_cookie_name,
        value=token,
        max_age=settings.auth_session_hours * 3600,
        httponly=True,
        samesite="lax",
        secure=settings.app_env.lower() == "production",
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    """Remove authentication cookie from response."""
    settings = get_settings()
    response.delete_cookie(key=settings.auth_cookie_name, path="/")
