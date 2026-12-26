# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Invite-only Google Sign-In authentication and role resolution.

Only users whose verified Google email is listed in ``MANAGER_EMAILS`` or
``EMPLOYEE_EMAILS`` are allowed to sign in. Everyone else is refused.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME = "expense_session"
DEFAULT_SESSION_TTL_SECONDS = 8 * 60 * 60  # 8 hours
MIN_SESSION_SECRET_LENGTH = 32

SAMPLE_SESSION_SECRET = "replace-with-a-long-random-secret"
_FORBIDDEN_SESSION_SECRETS: frozenset[str] = frozenset(
    {
        SAMPLE_SESSION_SECRET,
        "changeme",
        "change-me",
        "secret",
        "your-secret-here",
        "your-session-secret",
    }
)


class AuthError(Exception):
    """Authentication or authorization failure with an HTTP status code."""

    def __init__(self, detail: str, *, status_code: int = 401) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


@dataclass(frozen=True)
class AuthenticatedUser:
    """Verified signed-in user identity and assigned role."""

    email: str
    name: str
    role: Literal["employee", "manager"]

    def to_dict(self) -> dict[str, str]:
        return {
            "email": self.email,
            "name": self.name,
            "role": self.role,
        }


def _parse_email_list(raw: str | None) -> frozenset[str]:
    if not raw:
        return frozenset()
    return frozenset(
        item.strip().lower() for item in raw.split(",") if item.strip()
    )


def get_google_client_id() -> str:
    return (os.getenv("GOOGLE_OAUTH_CLIENT_ID") or "").strip()


def validate_session_secret(secret: str | None = None) -> str:
    """Validates SESSION_SECRET and refuses missing, short, or sample secrets."""
    raw = (os.getenv("SESSION_SECRET") if secret is None else secret) or ""
    cleaned = raw.strip()
    if not cleaned:
        raise RuntimeError(
            "SESSION_SECRET is missing. Set SESSION_SECRET to a random string of at least "
            f"{MIN_SESSION_SECRET_LENGTH} characters before starting the app."
        )
    lowered = cleaned.lower()
    if lowered in _FORBIDDEN_SESSION_SECRETS or "replace-with" in lowered:
        raise RuntimeError(
            "SESSION_SECRET is still set to the sample placeholder from .env.example. "
            "Replace it with a real random secret of at least "
            f"{MIN_SESSION_SECRET_LENGTH} characters."
        )
    if len(cleaned) < MIN_SESSION_SECRET_LENGTH:
        raise RuntimeError(
            f"SESSION_SECRET is too short ({len(cleaned)} characters). "
            f"Use at least {MIN_SESSION_SECRET_LENGTH} random characters."
        )
    return cleaned


def get_session_secret() -> str:
    return validate_session_secret()


def get_invited_lists() -> tuple[frozenset[str], frozenset[str]]:
    """Returns ``(manager_emails, employee_emails)`` from environment variables."""
    managers = _parse_email_list(os.getenv("MANAGER_EMAILS"))
    employees = _parse_email_list(os.getenv("EMPLOYEE_EMAILS"))
    return managers, employees


def resolve_invited_role(email: str) -> Literal["employee", "manager"]:
    """Maps an email to ``manager`` or ``employee``, refusing uninvited users."""
    normalized = email.strip().lower()
    if not normalized:
        raise AuthError("A verified Google email address is required.", status_code=401)

    managers, employees = get_invited_lists()
    if normalized in managers:
        return "manager"
    if normalized in employees:
        return "employee"

    raise AuthError(
        "Access denied: your email is not on the invite list. "
        "Ask your administrator to add it to MANAGER_EMAILS or EMPLOYEE_EMAILS.",
        status_code=403,
    )


def verify_google_id_token_default(token: str, client_id: str) -> dict[str, Any]:
    """Verifies a Google Sign-In ID token using Google's public keys."""
    if not client_id:
        raise AuthError(
            "Google Sign-In is not configured on this server (missing GOOGLE_OAUTH_CLIENT_ID).",
            status_code=503,
        )
    try:
        claims = google_id_token.verify_oauth2_token(
            token,
            google_requests.Request(),
            client_id,
        )
    except Exception as exc:
        logger.warning("Google ID token verification failed: %s", exc)
        raise AuthError("Invalid or expired Google sign-in token.", status_code=401) from exc

    if not isinstance(claims, dict):
        raise AuthError("Invalid Google sign-in token payload.", status_code=401)
    return claims


TokenVerifier = Callable[[str, str], dict[str, Any]]


def authenticate_google_token(
    token: str,
    *,
    verifier: TokenVerifier | None = None,
) -> AuthenticatedUser:
    """Verifies a Google ID token and enforces the MANAGER_EMAILS / EMPLOYEE_EMAILS invite list."""
    raw_token = (token or "").strip()
    if not raw_token:
        raise AuthError("Missing Google sign-in token.", status_code=401)

    verify_fn = verifier or verify_google_id_token_default
    client_id = get_google_client_id()
    claims = verify_fn(raw_token, client_id)

    if claims.get("email_verified") is not True:
        raise AuthError("Google account email is not verified.", status_code=401)

    email = str(claims.get("email") or "").strip().lower()
    if not email:
        raise AuthError("Google token did not include an email address.", status_code=401)

    name = str(claims.get("name") or "").strip() or email
    role = resolve_invited_role(email)
    return AuthenticatedUser(email=email, name=name, role=role)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_session_cookie_value(
    user: AuthenticatedUser,
    *,
    secret: str | None = None,
    ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS,
) -> str:
    """Signs a compact tamper-proof session token for the HttpOnly login cookie."""
    key = (secret or get_session_secret()).encode("utf-8")
    payload = {
        "email": user.email,
        "name": user.name,
        "exp": int(time.time()) + ttl_seconds,
    }
    encoded_payload = _b64url_encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    )
    signature = hmac.new(
        key, encoded_payload.encode("ascii"), hashlib.sha256
    ).digest()
    return f"{encoded_payload}.{_b64url_encode(signature)}"


def verify_session_cookie_value(
    cookie_value: str,
    *,
    secret: str | None = None,
) -> AuthenticatedUser:
    """Verifies the signed session cookie and re-checks the live invite list."""
    raw = (cookie_value or "").strip()
    if "." not in raw:
        raise AuthError("Invalid session cookie.", status_code=401)

    encoded_payload, encoded_sig = raw.split(".", 1)
    key = (secret or get_session_secret()).encode("utf-8")
    expected_sig = hmac.new(
        key, encoded_payload.encode("ascii"), hashlib.sha256
    ).digest()

    try:
        provided_sig = _b64url_decode(encoded_sig)
    except Exception as exc:
        raise AuthError("Malformed session cookie.", status_code=401) from exc

    if not hmac.compare_digest(provided_sig, expected_sig):
        raise AuthError("Invalid session signature.", status_code=401)

    try:
        payload = json.loads(_b64url_decode(encoded_payload).decode("utf-8"))
    except Exception as exc:
        raise AuthError("Corrupted session payload.", status_code=401) from exc

    exp = payload.get("exp")
    if not isinstance(exp, int) or exp < int(time.time()):
        raise AuthError("Your session has expired. Please sign in again.", status_code=401)

    email = str(payload.get("email") or "").strip().lower()
    name = str(payload.get("name") or "").strip() or email
    # Re-check invite lists on every request so revocations take effect immediately.
    role = resolve_invited_role(email)
    return AuthenticatedUser(email=email, name=name, role=role)
