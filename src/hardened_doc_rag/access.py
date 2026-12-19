"""Deep AccessGate module owning magic-link auth, HMAC session cookies, and rate/budget limits.

Zero FastAPI, Starlette, or Chainlit imports. Thin HTTP and WebSocket shells translate
request headers/cookies into these typed calls.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from urllib.parse import parse_qsl, urlsplit

from hardened_doc_rag.types import AuthIdentity, SessionId

__all__ = [
    "AUTH_HEADER",
    "COOKIE_NAME",
    "AccessGate",
    "AccessPolicy",
    "AuthRejected",
    "AuthThrottled",
    "QuotaPermit",
    "QuotaRejected",
    "SessionGrant",
    "extract_credential_candidate",
]

COOKIE_NAME = "rag_demo_session"
AUTH_HEADER = "x-authenticated-user"


@dataclass(frozen=True, slots=True)
class AccessPolicy:
    magic_token: str
    hmac_secret: str
    access_password: str | None = None
    session_ttl_seconds: int = 86_400
    per_session_limit: int = 15
    window_seconds: int = 600
    daily_global_budget: int = 150
    login_max_failures: int = 5
    login_failure_window_seconds: int = 300

    def __post_init__(self) -> None:
        if len(self.magic_token) < 16:
            raise ValueError("magic_token must be at least 16 characters")
        if len(self.hmac_secret) < 32:
            raise ValueError("hmac_secret must be at least 32 characters")
        if self.access_password is not None and len(self.access_password) < 8:
            raise ValueError("access_password must be at least 8 characters")
        if self.login_max_failures < 1:
            raise ValueError("login_max_failures must be at least 1")
        if self.login_failure_window_seconds < 1:
            raise ValueError("login_failure_window_seconds must be at least 1")

    @property
    def effective_password(self) -> str:
        return self.access_password if self.access_password is not None else self.magic_token


@dataclass(frozen=True, slots=True)
class SessionGrant:
    identity: AuthIdentity
    signed_cookie_value: str


@dataclass(frozen=True, slots=True)
class AuthRejected:
    reason: str


@dataclass(frozen=True, slots=True)
class AuthThrottled:
    retry_after_seconds: int
    reason: str = "too_many_login_attempts"


def extract_credential_candidate(raw_input: str) -> tuple[str, bool]:
    """Parse raw login input into (candidate_secret, is_magic_url)."""
    stripped = raw_input.strip()
    if not stripped:
        return ("", False)
    parsed = urlsplit(stripped)
    if parsed.query:
        for key, value in parse_qsl(parsed.query, keep_blank_values=True):
            if key == "token":
                return (value, True)
    return (stripped, False)


@dataclass(frozen=True, slots=True)
class QuotaPermit:
    session_remaining: int
    daily_remaining: int


@dataclass(frozen=True, slots=True)
class QuotaRejected:
    scope: str  # "session_window" | "daily_budget"
    retry_after_seconds: int
    message: str


class AccessGate:
    """Single owner of magic-link verification, cookie HMAC, and single-worker demo quotas."""

    def __init__(
        self,
        policy: AccessPolicy,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._policy = policy
        self._clock = clock
        self._session_timestamps: dict[SessionId, deque[float]] = defaultdict(deque)
        self._login_failures: dict[str, deque[float]] = {}
        self._budget_day: date = clock().date()
        self._daily_count: int = 0

    def _mint_session_grant(self) -> SessionGrant:
        now = self._clock()
        expires = now + timedelta(seconds=self._policy.session_ttl_seconds)
        session_id = SessionId(f"demo_{secrets.token_urlsafe(12)}")
        iat_ts = int(now.timestamp())
        exp_ts = int(expires.timestamp())
        payload = f"{session_id}.{iat_ts}.{exp_ts}"
        sig = self.sign_payload(payload, self._policy.hmac_secret)
        return SessionGrant(
            identity=AuthIdentity(session_id=session_id, issued_at=now, expires_at=expires),
            signed_cookie_value=f"{payload}.{sig}",
        )

    def _prune_login_failures(self, cutoff: float) -> None:
        for key in list(self._login_failures):
            window = self._login_failures[key]
            while window and window[0] <= cutoff:
                window.popleft()
            if not window:
                del self._login_failures[key]

    def exchange_magic_link(self, candidate_token: str) -> SessionGrant | AuthRejected:
        """Verify ?token= via constant-time compare and mint a signed HttpOnly session cookie."""
        if not hmac.compare_digest(
            candidate_token.encode("utf-8"), self._policy.magic_token.encode("utf-8")
        ):
            return AuthRejected(reason="invalid_magic_token")
        return self._mint_session_grant()

    def exchange_login_credential(
        self,
        raw_input: str,
        *,
        client_key: str,
    ) -> SessionGrant | AuthRejected | AuthThrottled:
        """Verify a shared password or pasted Magic Link with per-client failure throttling."""
        now_ts = self._clock().timestamp()
        window_seconds = self._policy.login_failure_window_seconds
        cutoff = now_ts - window_seconds
        if len(self._login_failures) > 4096:
            self._prune_login_failures(cutoff)

        window = self._login_failures.get(client_key)
        if window is not None:
            while window and window[0] <= cutoff:
                window.popleft()
            if not window:
                self._login_failures.pop(client_key, None)
                window = None

        if window is not None and len(window) >= self._policy.login_max_failures:
            retry_after = max(1, int(window[0] + window_seconds - now_ts))
            return AuthThrottled(retry_after_seconds=retry_after)

        candidate, is_magic_url = extract_credential_candidate(raw_input)
        candidate_bytes = candidate.encode("utf-8")
        matches_magic = hmac.compare_digest(
            candidate_bytes, self._policy.magic_token.encode("utf-8")
        )
        matches_password = hmac.compare_digest(
            candidate_bytes, self._policy.effective_password.encode("utf-8")
        )

        if candidate and (matches_magic or (not is_magic_url and matches_password)):
            self._login_failures.pop(client_key, None)
            return self._mint_session_grant()

        if window is None:
            window = deque()
            self._login_failures[client_key] = window
        window.append(now_ts)
        return AuthRejected(reason="invalid_credentials")

    def verify_cookie(self, cookie_value: str | None) -> AuthIdentity | AuthRejected:
        """Parse and validate HMAC signature and expiry on rag_demo_session cookie."""
        if not cookie_value:
            return AuthRejected(reason="missing_session_cookie")
        parts = cookie_value.split(".")
        if len(parts) != 4:
            return AuthRejected(reason="malformed_session_cookie")

        raw_session_id, iat_str, exp_str, provided_sig = parts
        payload = f"{raw_session_id}.{iat_str}.{exp_str}"
        expected_sig = self.sign_payload(payload, self._policy.hmac_secret)
        if not hmac.compare_digest(provided_sig.encode("utf-8"), expected_sig.encode("utf-8")):
            return AuthRejected(reason="invalid_cookie_signature")

        try:
            iat_dt = datetime.fromtimestamp(int(iat_str), tz=UTC)
            exp_dt = datetime.fromtimestamp(int(exp_str), tz=UTC)
        except ValueError:
            return AuthRejected(reason="invalid_cookie_timestamps")

        if self._clock() >= exp_dt:
            return AuthRejected(reason="session_expired")

        return AuthIdentity(
            session_id=SessionId(raw_session_id),
            issued_at=iat_dt,
            expires_at=exp_dt,
        )

    def authorize_turn(self, session_id: SessionId) -> QuotaPermit | QuotaRejected:
        """Atomically enforce per-session sliding window and global daily budget cap.

        Refused queries also count toward the daily cap to deter embedding API floods.
        """
        now = self._clock()
        today = now.date()
        if today != self._budget_day:
            self._budget_day = today
            self._daily_count = 0

        if self._daily_count >= self._policy.daily_global_budget:
            tomorrow = datetime(today.year, today.month, today.day, tzinfo=UTC) + timedelta(
                days=1
            )
            retry_after = max(1, int((tomorrow - now).total_seconds()))
            return QuotaRejected(
                scope="daily_budget",
                retry_after_seconds=retry_after,
                message="Global daily demo budget reached. Please try again tomorrow.",
            )

        now_ts = now.timestamp()
        cutoff = now_ts - self._policy.window_seconds
        window = self._session_timestamps[session_id]
        while window and window[0] <= cutoff:
            window.popleft()

        if len(window) >= self._policy.per_session_limit:
            retry_after = max(1, int(window[0] + self._policy.window_seconds - now_ts))
            return QuotaRejected(
                scope="session_window",
                retry_after_seconds=retry_after,
                message=(
                    f"Session rate limit ({self._policy.per_session_limit} requests / "
                    f"{self._policy.window_seconds // 60} min) exceeded. Retry in {retry_after}s."
                ),
            )

        window.append(now_ts)
        self._daily_count += 1
        return QuotaPermit(
            session_remaining=self._policy.per_session_limit - len(window),
            daily_remaining=self._policy.daily_global_budget - self._daily_count,
        )

    @staticmethod
    def sign_payload(payload: str, secret: str) -> str:
        return hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
