"""FastAPI entry point with Magic Link HMAC auth middleware, SSE streaming, and Chainlit mount.

Uses a pure ASGI middleware (never BaseHTTPMiddleware) so SSE streaming is unbuffered and
WebSocket connections receive the same stripped/verified authentication boundary.
"""

from __future__ import annotations

import importlib
import json
import pathlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qsl, urlencode

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field, field_validator
from starlette.requests import cookie_parser
from starlette.types import ASGIApp, Receive, Scope, Send

from hardened_doc_rag.access import (
    AUTH_HEADER,
    COOKIE_NAME,
    AccessGate,
    AccessPolicy,
    AuthRejected,
    QuotaRejected,
)
from hardened_doc_rag.config import AppSettings
from hardened_doc_rag.corpus import Corpus
from hardened_doc_rag.providers import (
    make_fallback_providers,
    make_page_image_store,
    make_provider,
    make_query_visual_reader,
    make_reranker,
)
from hardened_doc_rag.query_engine import QueryEngine
from hardened_doc_rag.types import (
    PROFILES,
    AnswerDeltaEvent,
    AnsweredOutcome,
    AuthIdentity,
    DocId,
    DomainId,
    FailedOutcome,
    ProfileName,
    QueryEvent,
    QueryRequest,
    RefusedOutcome,
    RetrievalCompletedEvent,
    RetryResetEvent,
    SearchFilter,
)

__all__ = [
    "MagicLinkAuthMiddleware",
    "QueryApiRequest",
    "WebRuntime",
    "create_app",
    "create_app_from_env",
    "format_sse_event",
    "get_active_runtime",
    "set_active_runtime",
]

PUBLIC_PATHS = frozenset({"/healthz"})
_AUTH_HEADER_BYTES = AUTH_HEADER.encode("latin-1")


@dataclass(frozen=True, slots=True)
class WebRuntime:
    """Shared runtime container accessed by both FastAPI endpoints and mounted Chainlit UI."""

    engine: QueryEngine
    gate: AccessGate
    default_domain: DomainId = DomainId("finance")


_ACTIVE_RUNTIME: WebRuntime | None = None


def set_active_runtime(runtime: WebRuntime | None) -> None:
    """Bind the process-level runtime used by mounted Chainlit callbacks."""
    global _ACTIVE_RUNTIME
    _ACTIVE_RUNTIME = runtime


def get_active_runtime() -> WebRuntime:
    """Return the active WebRuntime or raise if the server has not initialized it."""
    if _ACTIVE_RUNTIME is None:
        raise RuntimeError("WebRuntime has not been initialized")
    return _ACTIVE_RUNTIME


class QueryApiRequest(BaseModel):
    """HTTP JSON body for POST /api/query."""

    query: str = Field(min_length=1, max_length=4000)
    domain: str = Field(default="finance", min_length=1, max_length=64)
    doc_id: str | None = Field(default=None, max_length=256)
    has_table: bool | None = Field(default=None)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query", "domain")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be empty or whitespace")
        return stripped


def format_sse_event(event_name: str, payload: dict[str, Any]) -> str:
    """Encode a single Server-Sent Event frame."""
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def serialize_query_event(event: QueryEvent) -> tuple[str, dict[str, Any]]:
    """Translate a typed QueryEvent into an SSE (event_name, json_payload) pair."""
    if isinstance(event, RetrievalCompletedEvent):
        trace = event.trace
        return (
            "retrieval",
            {
                "gate_passed": trace.gate_passed,
                "refusal_reason": trace.refusal_reason.value if trace.refusal_reason else None,
                "max_dense_similarity": round(trace.max_dense_similarity, 4),
                "max_bm25_score": round(trace.max_bm25_score, 4),
                "top_rrf_score": round(trace.top_rrf_score, 4),
                "chunk_count": len(trace.chunks),
            },
        )
    if isinstance(event, AnswerDeltaEvent):
        return ("delta", {"text_delta": event.text_delta, "attempt": event.attempt})
    if isinstance(event, RetryResetEvent):
        return (
            "retry_reset",
            {"next_attempt": event.next_attempt, "validation_error": event.validation_error},
        )
    if isinstance(event, AnsweredOutcome):
        return (
            "answer",
            {
                "answer": event.answer.answer,
                "citations": [c.model_dump() for c in event.answer.citations],
                "confidence_note": event.answer.confidence_note,
                "attempts_used": event.attempts_used,
                "total_latency_ms": round(event.total_latency_ms, 2),
            },
        )
    if isinstance(event, RefusedOutcome):
        return (
            "refused",
            {
                "reason": event.reason.value,
                "refusal_message": event.refusal_message,
                "max_dense_similarity": round(event.trace.max_dense_similarity, 4),
                "max_bm25_score": round(event.trace.max_bm25_score, 4),
            },
        )
    if isinstance(event, FailedOutcome):
        return (
            "error",
            {"error_message": event.error_message, "attempts_used": event.attempts_used},
        )
    raise TypeError(f"Unsupported QueryEvent type: {type(event).__name__}")


def _extract_cookie(headers: list[tuple[bytes, bytes]], name: str) -> str | None:
    for key, value in headers:
        if key.lower() == b"cookie":
            parsed = cookie_parser(value.decode("latin-1"))
            if name in parsed:
                return parsed[name]
    return None


def _strip_auth_header(headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    return [(k, v) for k, v in headers if k.lower() != _AUTH_HEADER_BYTES]


def _is_forwarded_https(headers: list[tuple[bytes, bytes]]) -> bool:
    for key, value in headers:
        if key.lower() == b"x-forwarded-proto":
            first_proto = value.decode("latin-1").split(",", 1)[0].strip().lower()
            if first_proto == "https":
                return True
    return False


def _sanitize_redirect_path(raw_path: str) -> str:
    if (
        not raw_path.startswith("/")
        or raw_path.startswith("//")
        or "\\" in raw_path
        or "\r" in raw_path
        or "\n" in raw_path
    ):
        return "/"
    return raw_path


def _extract_token_and_clean_url(scope: Scope) -> tuple[str | None, str]:
    raw_query = scope.get("query_string", b"").decode("latin-1")
    pairs = parse_qsl(raw_query, keep_blank_values=True)
    token: str | None = None
    kept: list[tuple[str, str]] = []
    for k, v in pairs:
        if k == "token":
            if token is None:
                token = v
        else:
            kept.append((k, v))
    path = _sanitize_redirect_path(str(scope.get("path", "/")))
    clean_query = urlencode(kept)
    clean_url = f"{path}?{clean_query}" if clean_query else path
    return token, clean_url


class MagicLinkAuthMiddleware:
    """Pure ASGI middleware enforcing Magic Link -> HttpOnly HMAC cookie auth.

    - Always strips client-supplied `X-Authenticated-User` before verification.
    - Exchanges `?token=<MAGIC_TOKEN>` on GET for a signed `rag_demo_session` cookie
      and redirects to the token-free URL.
    - Verifies `rag_demo_session` cookie on all non-public HTTP and WebSocket scopes
      and injects verified `X-Authenticated-User` for downstream Chainlit/FastAPI handlers.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        gate: AccessGate,
        secure_cookies: bool = False,
        cookie_ttl_seconds: int = 86_400,
    ) -> None:
        self._app = app
        self._gate = gate
        self._secure_cookies = secure_cookies
        self._cookie_ttl_seconds = cookie_ttl_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope.get("type")
        if scope_type not in ("http", "websocket"):
            await self._app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        raw_headers = list(scope.get("headers", []))
        sanitized_headers = _strip_auth_header(raw_headers)
        scope["headers"] = sanitized_headers

        if scope_type == "http" and path in PUBLIC_PATHS:
            await self._app(scope, receive, send)
            return

        if scope_type == "http" and scope.get("method") == "GET":
            token, clean_url = _extract_token_and_clean_url(scope)
            if token is not None:
                await self._handle_magic_exchange(scope, receive, send, token, clean_url)
                return

        cookie_val = _extract_cookie(sanitized_headers, COOKIE_NAME)
        verified = self._gate.verify_cookie(cookie_val)
        if isinstance(verified, AuthRejected):
            if scope_type == "http":
                resp = JSONResponse({"detail": verified.reason}, status_code=401)
                await resp(scope, receive, send)
            else:
                await send({"type": "websocket.close", "code": 1008})
            return

        scope["headers"] = [
            *sanitized_headers,
            (_AUTH_HEADER_BYTES, str(verified.session_id).encode("utf-8")),
        ]
        state = scope.setdefault("state", {})
        state["auth_identity"] = verified
        await self._app(scope, receive, send)

    async def _handle_magic_exchange(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        token: str,
        clean_url: str,
    ) -> None:
        grant = self._gate.exchange_magic_link(token)
        if isinstance(grant, AuthRejected):
            resp = JSONResponse({"detail": grant.reason}, status_code=401)
            await resp(scope, receive, send)
            return

        is_https = scope.get("scheme") == "https" or _is_forwarded_https(
            list(scope.get("headers", []))
        )
        max_age = max(
            1,
            int((grant.identity.expires_at - grant.identity.issued_at).total_seconds()),
        )
        redirect = RedirectResponse(url=clean_url, status_code=303)
        redirect.set_cookie(
            key=COOKIE_NAME,
            value=grant.signed_cookie_value,
            max_age=max_age,
            httponly=True,
            secure=self._secure_cookies or is_https,
            samesite="lax",
            path="/",
        )
        await redirect(scope, receive, send)


def _mount_chainlit_ui(app: FastAPI, mount_path: str = "/chat") -> None:
    try:
        cl_utils = importlib.import_module("chainlit.utils")
    except ImportError as exc:
        raise RuntimeError(
            "Chainlit UI requested (mount_ui=True) but `chainlit` is not installed. "
            "Install optional extra via `uv sync --extra ui`."
        ) from exc

    target = str(pathlib.Path(__file__).with_name("chainlit_ui.py"))
    cl_utils.mount_chainlit(app=app, target=target, path=mount_path)


def _get_auth_identity(request: Request) -> AuthIdentity:
    identity = getattr(request.state, "auth_identity", None)
    if not isinstance(identity, AuthIdentity):
        raise HTTPException(status_code=401, detail="missing_authenticated_session")
    return identity


async def _stream_query_sse(
    engine: QueryEngine,
    query_req: QueryRequest,
) -> AsyncIterator[str]:
    try:
        async for event in engine.ask(query_req):
            name, data = serialize_query_event(event)
            yield format_sse_event(name, data)
    except Exception as exc:
        yield format_sse_event(
            "error",
            {"error_message": f"Internal query error: {exc}", "attempts_used": 0},
        )


def create_app(
    *,
    engine: QueryEngine | None = None,
    gate: AccessGate | None = None,
    settings: AppSettings | None = None,
    profile_name: ProfileName = ProfileName.V3_HARDENED,
    mount_ui: bool = False,
    secure_cookies: bool = False,
) -> FastAPI:
    """Create the FastAPI application with Magic Link middleware and SSE query endpoint."""
    cfg = settings or AppSettings()
    resolved_gate = gate or AccessGate(
        AccessPolicy(
            magic_token=cfg.magic_token,
            hmac_secret=cfg.session_secret,
            per_session_limit=cfg.per_session_limit,
            window_seconds=cfg.per_session_window_seconds,
            daily_global_budget=cfg.daily_global_budget,
        )
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if engine is not None:
            runtime = WebRuntime(engine=engine, gate=resolved_gate)
            app.state.runtime = runtime
            set_active_runtime(runtime)
            try:
                yield
            finally:
                set_active_runtime(None)
            return

        async with AsyncConnectionPool(conninfo=cfg.database_url, open=False) as pool:
            provider = make_provider(cfg)
            reranker = make_reranker(cfg)
            corpus = Corpus(
                pool,
                provider,
                profile=PROFILES[profile_name],
                thresholds=cfg.relevance_thresholds,
                reranker=reranker,
            )
            await corpus.ensure_ready()
            live_engine = QueryEngine(
                corpus,
                provider,
                fallback_providers=make_fallback_providers(cfg, share_from=provider),
                visual_reader=make_query_visual_reader(cfg),
                page_image_store=make_page_image_store(cfg),
                generation_policy=cfg.generation_policy,
            )
            runtime = WebRuntime(engine=live_engine, gate=resolved_gate)
            app.state.pool = pool
            app.state.runtime = runtime
            set_active_runtime(runtime)
            try:
                yield
            finally:
                set_active_runtime(None)

    app = FastAPI(title="hardened-doc-rag", version="0.1.0", lifespan=lifespan)
    if engine is not None:
        runtime = WebRuntime(engine=engine, gate=resolved_gate)
        app.state.runtime = runtime
        set_active_runtime(runtime)

    app.add_middleware(
        MagicLinkAuthMiddleware,
        gate=resolved_gate,
        secure_cookies=secure_cookies,
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/me")
    async def me(request: Request) -> dict[str, str]:
        identity = _get_auth_identity(request)
        return {
            "session_id": str(identity.session_id),
            "expires_at": identity.expires_at.isoformat(),
        }

    @app.post("/api/query")
    async def query_sse(payload: QueryApiRequest, request: Request) -> StreamingResponse:
        identity = _get_auth_identity(request)
        runtime: WebRuntime = request.app.state.runtime
        permit = runtime.gate.authorize_turn(identity.session_id)
        if isinstance(permit, QuotaRejected):
            raise HTTPException(
                status_code=429,
                detail={"message": permit.message, "scope": permit.scope},
                headers={"Retry-After": str(permit.retry_after_seconds)},
            )

        query_req = QueryRequest(
            query=payload.query,
            filters=SearchFilter(
                domain=DomainId(payload.domain),
                doc_id=DocId(payload.doc_id) if payload.doc_id else None,
                has_table=payload.has_table,
            ),
            top_k=payload.top_k,
        )

        return StreamingResponse(
            _stream_query_sse(runtime.engine, query_req),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-RateLimit-Session-Remaining": str(permit.session_remaining),
                "X-RateLimit-Daily-Remaining": str(permit.daily_remaining),
            },
        )

    if mount_ui:
        @app.get("/")
        async def root_redirect() -> RedirectResponse:
            return RedirectResponse(url="/chat", status_code=302)

        _mount_chainlit_ui(app, mount_path="/chat")

    return app


def create_app_from_env(*, mount_ui: bool = True, secure_cookies: bool = False) -> FastAPI:
    """Entry point used by `hardened-rag serve` and ASGI servers."""
    return create_app(
        settings=AppSettings(),
        mount_ui=mount_ui,
        secure_cookies=secure_cookies,
    )
