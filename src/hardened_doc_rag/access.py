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

from hardened_doc_rag.types import AuthIdentity, SessionId

__all__ = [
    "AUTH_HEADER",
    "COOKIE_NAME",
    "AccessGate",
    "AccessPolicy",
    "AuthRejected",
    "QuotaPermit",
    "QuotaRejected",
    "SessionGrant",
]

COOKIE_NAME = "rag_demo_session"
AUTH_HEADER = "x-authenticated-user"


@dataclass(frozen=True, slots=True)
class AccessPolicy:
    magic_token: str
    hmac_secret: str
    session_ttl_seconds: int = 86_400
    per_session_limit: int = 15
    window_seconds: int = 600
    daily_global_budget: int = 150

    def __post_init__(self) -> None:
        if len(self.magic_token) < 16:
            raise ValueError("magic_token must be at least 16 characters")
        if len(self.hmac_secret) < 32:
            raise ValueError("hmac_secret must be at least 32 characters")


@dataclass(frozen=True, slots=True)
class SessionGrant:
    identity: AuthIdentity
    signed_cookie_value: str


@dataclass(frozen=True, slots=True)
class AuthRejected:
    reason: str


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
        self._budget_day: date = clock().date()
        self._daily_count: int = 0

    def exchange_magic_link(self, candidate_token: str) -> SessionGrant | AuthRejected:
        """Verify ?token= via constant-time compare and mint a signed HttpOnly session cookie."""
        if not hmac.compare_digest(
            candidate_token.encode("utf-8"), self._policy.magic_token.encode("utf-8")
        ):
            return AuthRejected(reason="invalid_magic_token")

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
