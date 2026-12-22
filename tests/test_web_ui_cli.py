"""Unit tests for FastAPI web layer, Magic Link auth middleware, SSE streaming, Chainlit helpers, and CLI."""

from __future__ import annotations

import json
import pathlib
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from typing import Any, cast
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import AsyncConnectionPool
from starlette.websockets import WebSocketDisconnect
from typer.testing import CliRunner

from hardened_doc_rag import cli as cli_module
from hardened_doc_rag.access import COOKIE_NAME, AccessGate, AccessPolicy
from hardened_doc_rag.chainlit_ui import (
    ALL_DOMAINS_PROFILE,
    SHOWCASE_STARTERS,
    DomainProfileSpec,
    _handle_query_event,
    _load_available_domains,
    build_domain_profiles,
    format_citation_cards,
    format_domain_label,
    format_retrieval_step,
    resolve_header_session,
    resolve_selected_domain,
)
from hardened_doc_rag.cli import app as cli_app
from hardened_doc_rag.cli import discover_pdf_paths, iter_pdf_sources, load_pdf_sources
from hardened_doc_rag.config import AppSettings
from hardened_doc_rag.corpus import (
    HNSW_VECTOR_INDEX_NAME,
    Corpus,
    HnswIndexMode,
    ParserUnavailableError,
    PdfReadFailure,
    PreparseDocumentResult,
    PreparseReport,
    VectorIndexRebuildResult,
)
from hardened_doc_rag.query_engine import QueryEngine
from hardened_doc_rag.types import (
    PROFILES,
    VECTOR_DIMENSIONS,
    AnswerDeltaEvent,
    AnsweredOutcome,
    ChatMessage,
    ChunkId,
    Citation,
    CitedAnswer,
    DocId,
    DomainId,
    EmbedPurpose,
    FailedOutcome,
    GenerationOptions,
    GroundedEvidence,
    ModelCompletionDone,
    ModelStreamChunk,
    ModelTextDelta,
    PdfSource,
    ProfileName,
    ProviderError,
    ProviderErrorKind,
    RefusalReason,
    RefusedOutcome,
    RefusedRetrieval,
    RelevanceThresholds,
    RetrievalCompletedEvent,
    RetrievalDecision,
    RetrievalTrace,
    RetryResetEvent,
    ScoredChunk,
    SearchFilter,
    Vector,
)
from hardened_doc_rag.web import (
    _sanitize_redirect_path,
    create_app,
    create_app_from_env,
    get_active_runtime,
    make_db_pool,
    serialize_query_event,
    set_active_runtime,
)

TEST_MAGIC_TOKEN = "demo-magic-token-123456"
TEST_HMAC_SECRET = "b" * 32


class _FakeCorpus:
    def __init__(
        self,
        decision: RetrievalDecision,
        *,
        domains: Sequence[DomainId] = (DomainId("finance"),),
    ) -> None:
        self.profile = PROFILES[ProfileName.V3_HARDENED]
        self._decision = decision
        self._domains = tuple(domains)

    async def retrieve(
        self,
        query: str,
        *,
        filters: SearchFilter,
        top_k: int = 5,
    ) -> RetrievalDecision:
        _ = (query, filters, top_k)
        return self._decision

    async def list_domains(self) -> tuple[DomainId, ...]:
        return self._domains


class _ScriptedProvider:
    def __init__(self, payloads: list[str]) -> None:
        self._payloads = list(payloads)
        self.calls = 0

    @property
    def dimensions(self) -> int:
        return VECTOR_DIMENSIONS

    async def embed(self, texts: Sequence[str], *, purpose: EmbedPurpose) -> list[Vector]:
        _ = (texts, purpose)
        return []

    async def stream_structured(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any],
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[ModelStreamChunk]:
        _ = (messages, json_schema, options)
        raw = self._payloads[self.calls]
        self.calls += 1
        mid = max(1, len(raw) // 2)
        yield ModelTextDelta(delta=raw[:mid])
        yield ModelTextDelta(delta=raw[mid:])
        yield ModelCompletionDone(raw_json=raw, input_tokens=40, output_tokens=20)


def _sample_chunk() -> ScoredChunk:
    return ScoredChunk(
        chunk_id=ChunkId(uuid4()),
        doc_id=DocId("q4_10k"),
        page_number=2,
        domain=DomainId("finance"),
        has_table=True,
        content="| Segment | Margin |\n| --- | --- |\n| Cloud | 31.4% |",
        dense_similarity=0.82,
        bm25_score=0.45,
        rrf_score=0.032,
    )


def _make_test_gate(
    *,
    per_session_limit: int = 15,
    daily_budget: int = 150,
    access_password: str | None = None,
    login_max_failures: int = 5,
    login_failure_window_seconds: int = 300,
) -> AccessGate:
    fixed_now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
    return AccessGate(
        AccessPolicy(
            magic_token=TEST_MAGIC_TOKEN,
            hmac_secret=TEST_HMAC_SECRET,
            access_password=access_password,
            per_session_limit=per_session_limit,
            daily_global_budget=daily_budget,
            login_max_failures=login_max_failures,
            login_failure_window_seconds=login_failure_window_seconds,
        ),
        clock=lambda: fixed_now,
    )


def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_line = line[len("data: ") :]
        events.append((event_name, json.loads(data_line)))
    return events


class TestMagicLinkAndWebApi:
    def test_healthz_is_public_and_spoofed_header_is_rejected(self) -> None:
        chunk = _sample_chunk()
        evidence = GroundedEvidence(
            query="Cloud margin?",
            chunks=(chunk,),
            max_dense_similarity=0.82,
            max_bm25_score=0.45,
            top_rrf_score=0.032,
            thresholds=RelevanceThresholds(),
        )
        engine = QueryEngine(cast(Corpus, _FakeCorpus(evidence)), _ScriptedProvider([]))
        app = create_app(engine=engine, gate=_make_test_gate())

        with TestClient(app) as client:
            assert client.get("/healthz").status_code == 200

            # Unauthenticated request rejected even with spoofed X-Authenticated-User header
            resp = client.get("/api/me", headers={"X-Authenticated-User": "spoofed_admin"})
            assert resp.status_code == 401
            assert resp.json()["detail"] == "missing_session_cookie"

            # Invalid magic token rejected
            bad_tok = client.get("/api/me?token=wrong-token-value", follow_redirects=False)
            assert bad_tok.status_code == 401
            assert bad_tok.json()["detail"] == "invalid_magic_token"

    def test_magic_link_exchange_redirects_cleanly_and_sets_httponly_cookie(self) -> None:
        chunk = _sample_chunk()
        evidence = GroundedEvidence(
            query="Cloud margin?",
            chunks=(chunk,),
            max_dense_similarity=0.82,
            max_bm25_score=0.45,
            top_rrf_score=0.032,
            thresholds=RelevanceThresholds(),
        )
        engine = QueryEngine(cast(Corpus, _FakeCorpus(evidence)), _ScriptedProvider([]))
        app = create_app(engine=engine, gate=_make_test_gate())

        with TestClient(app) as client:
            resp = client.get(
                f"/api/me?token={TEST_MAGIC_TOKEN}&foo=bar",
                follow_redirects=False,
            )
            assert resp.status_code == 303
            assert resp.headers["location"] == "/api/me?foo=bar"
            set_cookie = resp.headers["set-cookie"]
            assert COOKIE_NAME in set_cookie
            assert "HttpOnly" in set_cookie

            # Spoofed header must be stripped and replaced with verified session_id
            me_resp = client.get("/api/me", headers={"X-Authenticated-User": "spoofed_admin"})
            assert me_resp.status_code == 200
            session_id = me_resp.json()["session_id"]
            assert session_id.startswith("demo_")
            assert session_id != "spoofed_admin"

    def test_query_sse_streams_answer_and_retry_reset(self) -> None:
        chunk = _sample_chunk()
        evidence = GroundedEvidence(
            query="Cloud margin?",
            chunks=(chunk,),
            max_dense_similarity=0.82,
            max_bm25_score=0.45,
            top_rrf_score=0.032,
            thresholds=RelevanceThresholds(),
        )
        bad_payload = json.dumps(
            {
                "answer": "Cloud margin was 31.4%.",
                "citations": [{"doc_id": "q4_10k", "page_number": 99, "quote": "31.4%"}],
                "confidence_note": None,
            }
        )
        good_payload = json.dumps(
            {
                "answer": "Cloud margin was 31.4%.",
                "citations": [{"doc_id": "q4_10k", "page_number": 2, "quote": "Cloud | 31.4%"}],
                "confidence_note": None,
            }
        )
        provider = _ScriptedProvider([bad_payload, good_payload])
        engine = QueryEngine(cast(Corpus, _FakeCorpus(evidence)), provider)
        app = create_app(engine=engine, gate=_make_test_gate())

        with TestClient(app) as client:
            client.get(f"/api/me?token={TEST_MAGIC_TOKEN}")
            resp = client.post("/api/query", json={"query": "What was Cloud margin?"})
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            assert resp.headers["x-ratelimit-session-remaining"] == "14"
            assert resp.headers["x-ratelimit-daily-remaining"] == "149"

            events = _parse_sse(resp.text)
            names = [name for name, _ in events]
            assert names[0] == "retrieval"
            assert "retry_reset" in names
            assert names[-1] == "answer"
            answer_data = events[-1][1]
            assert answer_data["attempts_used"] == 2
            assert answer_data["citations"][0]["page_number"] == 2

    def test_refused_query_streams_refused_event_and_enforces_rate_limit(self) -> None:
        refused = RefusedRetrieval(
            query="How do I bake bread?",
            reason=RefusalReason.BELOW_RELEVANCE_THRESHOLD,
            max_dense_similarity=0.11,
            max_bm25_score=0.0,
            top_rrf_score=0.0,
            thresholds=RelevanceThresholds(),
            candidates_inspected=(),
        )
        provider = _ScriptedProvider([])
        engine = QueryEngine(cast(Corpus, _FakeCorpus(refused)), provider)
        app = create_app(engine=engine, gate=_make_test_gate(per_session_limit=1, daily_budget=5))

        with TestClient(app) as client:
            client.get(f"/api/me?token={TEST_MAGIC_TOKEN}")
            first = client.post("/api/query", json={"query": "How do I bake bread?"})
            assert first.status_code == 200
            assert first.headers["x-ratelimit-session-remaining"] == "0"
            assert first.headers["x-ratelimit-daily-remaining"] == "4"
            events = _parse_sse(first.text)
            assert [name for name, _ in events] == ["retrieval", "refused"]
            assert provider.calls == 0

            # Second turn hits per-session limit (429) because refused turn counted
            second = client.post("/api/query", json={"query": "Another question"})
            assert second.status_code == 429
            assert "retry-after" in second.headers

    def test_websocket_without_cookie_is_rejected_with_1008(self) -> None:
        refused = RefusedRetrieval(
            query="q",
            reason=RefusalReason.NO_CANDIDATE_CHUNKS,
            max_dense_similarity=0.0,
            max_bm25_score=0.0,
            top_rrf_score=0.0,
            thresholds=RelevanceThresholds(),
            candidates_inspected=(),
        )
        engine = QueryEngine(cast(Corpus, _FakeCorpus(refused)), _ScriptedProvider([]))
        app = create_app(engine=engine, gate=_make_test_gate())

        with (
            TestClient(app) as client,
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect("/chat/ws"),
        ):
            pass
        assert exc_info.value.code == 1008

    def test_runtime_guard_raises_when_uninitialized(self) -> None:
        set_active_runtime(None)
        with pytest.raises(RuntimeError, match="not been initialized"):
            get_active_runtime()

    def test_open_redirect_duplicate_token_cookie_parser_and_whitespace_query(self) -> None:
        assert _sanitize_redirect_path("//evil.com/steal") == "/"
        assert _sanitize_redirect_path("/\\evil.com") == "/"
        assert _sanitize_redirect_path("/api/me") == "/api/me"

        chunk = _sample_chunk()
        evidence = GroundedEvidence(
            query="q",
            chunks=(chunk,),
            max_dense_similarity=0.82,
            max_bm25_score=0.45,
            top_rrf_score=0.032,
            thresholds=RelevanceThresholds(),
        )
        engine = QueryEngine(cast(Corpus, _FakeCorpus(evidence)), _ScriptedProvider([]))
        app = create_app(engine=engine, gate=_make_test_gate(per_session_limit=2, daily_budget=5))

        with TestClient(app) as client:
            # Duplicate ?token= params must all be stripped from Location
            dup = client.get(
                f"/api/me?token={TEST_MAGIC_TOKEN}&token={TEST_MAGIC_TOKEN}&ok=1",
                headers={"X-Forwarded-Proto": "https"},
                follow_redirects=False,
            )
            assert dup.status_code == 303
            assert dup.headers["location"] == "/api/me?ok=1"
            assert "Secure" in dup.headers["set-cookie"]

            # Non-strict sibling cookie must not break rag_demo_session parsing
            cookie_val = client.cookies.get(COOKIE_NAME)
            assert cookie_val is not None
            sibling_resp = client.get(
                "/api/me",
                headers={"Cookie": f"foo=bar; bad[key]=1; {COOKIE_NAME}={cookie_val}"},
            )
            assert sibling_resp.status_code == 200

            # Whitespace-only query returns 422 without burning quota
            blank = client.post(
                "/api/query",
                json={"query": "   "},
                headers={"Cookie": f"{COOKIE_NAME}={cookie_val}"},
            )
            assert blank.status_code == 422

        # FailedOutcome SSE serialization
        err_name, err_data = serialize_query_event(
            FailedOutcome(
                error_message="schema mismatch",
                trace=RetrievalTrace(
                    gate_passed=True,
                    refusal_reason=None,
                    max_dense_similarity=0.8,
                    max_bm25_score=0.4,
                    top_rrf_score=0.03,
                    chunks=(),
                ),
                attempts_used=3,
            )
        )
        assert err_name == "error"
        assert err_data["attempts_used"] == 3

    def test_browser_html_redirects_to_login_while_api_returns_401(self) -> None:
        chunk = _sample_chunk()
        evidence = GroundedEvidence(
            query="q",
            chunks=(chunk,),
            max_dense_similarity=0.82,
            max_bm25_score=0.45,
            top_rrf_score=0.032,
            thresholds=RelevanceThresholds(),
        )
        engine = QueryEngine(cast(Corpus, _FakeCorpus(evidence)), _ScriptedProvider([]))
        app = create_app(engine=engine, gate=_make_test_gate())

        with TestClient(app) as client:
            browser_resp = client.get(
                "/api/me?foo=1",
                headers={"Accept": "text/html,application/xhtml+xml"},
                follow_redirects=False,
            )
            assert browser_resp.status_code == 303
            assert browser_resp.headers["location"] == "/login?next=%2Fapi%2Fme%3Ffoo%3D1"

            root_browser = client.get(
                "/",
                headers={"Accept": "text/html"},
                follow_redirects=False,
            )
            assert root_browser.status_code == 303
            assert root_browser.headers["location"] == "/login"

            api_resp = client.get(
                "/api/me",
                headers={"Accept": "*/*"},
                follow_redirects=False,
            )
            assert api_resp.status_code == 401
            assert api_resp.json()["detail"] == "missing_session_cookie"

    def test_login_form_password_magic_link_throttling_and_logout(self) -> None:
        chunk = _sample_chunk()
        evidence = GroundedEvidence(
            query="q",
            chunks=(chunk,),
            max_dense_similarity=0.82,
            max_bm25_score=0.45,
            top_rrf_score=0.032,
            thresholds=RelevanceThresholds(),
        )
        engine = QueryEngine(cast(Corpus, _FakeCorpus(evidence)), _ScriptedProvider([]))
        app = create_app(
            engine=engine,
            gate=_make_test_gate(
                access_password="demo-password-99",
                login_max_failures=2,
                login_failure_window_seconds=120,
            ),
        )

        with TestClient(app) as client:
            login_get = client.get("/login?next=/api/me")
            assert login_get.status_code == 200
            assert login_get.headers["cache-control"] == "no-store"
            assert 'name="credential"' in login_get.text
            assert 'value="/api/me"' in login_get.text

            bad_1 = client.post(
                "/login",
                data={"credential": "wrong-pass", "next": "/api/me"},
                follow_redirects=False,
            )
            assert bad_1.status_code == 401
            assert bad_1.headers["cache-control"] == "no-store"

            bad_2 = client.post(
                "/login",
                data={"credential": "wrong-pass-2", "next": "/api/me"},
                follow_redirects=False,
            )
            assert bad_2.status_code == 401

            throttled = client.post(
                "/login",
                data={"credential": "demo-password-99", "next": "/api/me"},
                follow_redirects=False,
            )
            assert throttled.status_code == 429
            assert throttled.headers["retry-after"] == "120"
            assert throttled.headers["cache-control"] == "no-store"

        fresh_app = create_app(
            engine=engine,
            gate=_make_test_gate(access_password="demo-password-99"),
        )
        with TestClient(fresh_app) as client:
            ok_pass = client.post(
                "/login",
                data={"credential": "demo-password-99", "next": "//evil.com/steal"},
                follow_redirects=False,
            )
            assert ok_pass.status_code == 303
            assert ok_pass.headers["location"] == "/"
            assert COOKIE_NAME in ok_pass.headers["set-cookie"]
            assert "HttpOnly" in ok_pass.headers["set-cookie"]

            already_authed = client.get("/login?next=/api/me", follow_redirects=False)
            assert already_authed.status_code == 303
            assert already_authed.headers["location"] == "/api/me"

            logout_resp = client.post("/logout", follow_redirects=False)
            assert logout_resp.status_code == 303
            assert logout_resp.headers["location"] == "/login"
            set_cookies = logout_resp.headers.get_list("set-cookie")
            assert any(COOKIE_NAME in c and "Max-Age=0" in c for c in set_cookies)
            assert any("access_token" in c and "Max-Age=0" in c for c in set_cookies)

            magic_post = client.post(
                "/login",
                data={
                    "credential": f"https://demo.example.com/chat?token={TEST_MAGIC_TOKEN}",
                    "next": "/api/me",
                },
                follow_redirects=False,
            )
            assert magic_post.status_code == 303
            assert magic_post.headers["location"] == "/api/me"
            assert client.get("/api/me").status_code == 200


class TestChainlitUiHelpers:
    def test_starters_and_header_resolution(self) -> None:
        assert len(SHOWCASE_STARTERS) == 3
        assert resolve_header_session({"X-Authenticated-User": " demo_abc "}) == "demo_abc"
        assert resolve_header_session({"x-authenticated-user": "   "}) is None
        assert resolve_header_session({}) is None

    def test_format_retrieval_step_and_citation_cards(self) -> None:
        chunk = _sample_chunk()
        pass_trace = RetrievalTrace(
            gate_passed=True,
            refusal_reason=None,
            max_dense_similarity=0.82,
            max_bm25_score=0.45,
            top_rrf_score=0.032,
            chunks=(chunk,),
        )
        rendered_pass = format_retrieval_step(pass_trace)
        assert "`PASS`" in rendered_pass
        assert "`q4_10k` p.2 `[table]`" in rendered_pass

        refused_trace = RetrievalTrace(
            gate_passed=False,
            refusal_reason=RefusalReason.BELOW_RELEVANCE_THRESHOLD,
            max_dense_similarity=0.12,
            max_bm25_score=0.0,
            top_rrf_score=0.0,
            chunks=(),
        )
        rendered_refused = format_retrieval_step(refused_trace)
        assert "REFUSED (below_relevance_threshold)" in rendered_refused

        answer = CitedAnswer(
            answer="Cloud operating margin was 31.4%.",
            citations=[Citation(doc_id="q4_10k", page_number=2, quote="Line 1\nLine 2")],
            confidence_note=None,
        )
        cards = format_citation_cards(answer)
        assert len(cards) == 1
        assert cards[0].name == "[1] q4_10k p.2"
        assert "> Line 1\n> Line 2" in cards[0].content

    async def test_handle_query_event_all_branches(self) -> None:
        class _FakeStep:
            def __init__(self, name: str, type: str) -> None:
                self.name = name
                self.type = type
                self.output = ""

            async def __aenter__(self) -> _FakeStep:
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

        class _FakeText:
            def __init__(self, name: str, content: str, display: str) -> None:
                self.name = name
                self.content = content
                self.display = display

        class _FakeCl:
            Step = _FakeStep
            Text = _FakeText

        class _FakeReply:
            def __init__(self) -> None:
                self.content = ""
                self.elements: list[Any] = []
                self.tokens: list[str] = []
                self.updates = 0

            async def stream_token(self, token: str) -> None:
                self.tokens.append(token)
                self.content += token

            async def update(self) -> None:
                self.updates += 1

        trace = RetrievalTrace(
            gate_passed=True,
            refusal_reason=None,
            max_dense_similarity=0.82,
            max_bm25_score=0.45,
            top_rrf_score=0.032,
            chunks=(_sample_chunk(),),
        )
        reply = _FakeReply()
        await _handle_query_event(_FakeCl, reply, RetrievalCompletedEvent(trace=trace))
        await _handle_query_event(_FakeCl, reply, AnswerDeltaEvent(text_delta="Hello ", attempt=1))
        await _handle_query_event(_FakeCl, reply, RetryResetEvent(next_attempt=2, validation_error="bad"))
        assert reply.content == ""
        answer = CitedAnswer(
            answer="Final answer.",
            citations=[Citation(doc_id="q4_10k", page_number=2, quote="31.4%")],
            confidence_note=None,
        )
        await _handle_query_event(
            _FakeCl,
            reply,
            AnsweredOutcome(answer=answer, trace=trace, attempts_used=2, total_latency_ms=12.0),
        )
        assert reply.content == "Final answer."
        assert len(reply.elements) == 1
        await _handle_query_event(
            _FakeCl,
            reply,
            RefusedOutcome(
                reason=RefusalReason.BELOW_RELEVANCE_THRESHOLD,
                trace=trace,
                refusal_message="Cannot answer.",
            ),
        )
        assert reply.content == "Cannot answer."
        await _handle_query_event(
            _FakeCl,
            reply,
            FailedOutcome(error_message="boom", trace=trace, attempts_used=3),
        )
        assert "boom" in reply.content

    def test_format_domain_label(self) -> None:
        assert format_domain_label("finance") == "Finance"
        assert format_domain_label("clinical_trials-v2") == "Clinical Trials V2"
        assert format_domain_label("crm") == "CRM"
        assert format_domain_label("enterprise_crm-ops") == "Enterprise CRM Ops"
        assert format_domain_label("  __finance--  ") == "Finance"

    def test_build_domain_profiles_single_multi_empty_and_default_fallback(self) -> None:
        empty_profiles = build_domain_profiles((), default_domain=DomainId("finance"))
        assert empty_profiles == [
            DomainProfileSpec(
                name="finance",
                display_name="Finance",
                markdown_description="Search indexed **Finance** documents.",
                default=True,
            )
        ]

        single_profiles = build_domain_profiles(
            (DomainId("finance"), DomainId("finance")),
            default_domain=DomainId("finance"),
        )
        assert [p.name for p in single_profiles] == ["finance"]
        assert single_profiles[0].default is True

        multi_profiles = build_domain_profiles(
            (DomainId("healthcare"), DomainId("crm"), DomainId("finance")),
            default_domain=DomainId("finance"),
        )
        assert [p.name for p in multi_profiles] == ["crm", "finance", "healthcare", ALL_DOMAINS_PROFILE]
        assert [p.display_name for p in multi_profiles] == [
            "CRM",
            "Finance",
            "Healthcare",
            "All Domains",
        ]
        assert [p.default for p in multi_profiles] == [False, True, False, False]

        missing_default_profiles = build_domain_profiles(
            (DomainId("legal"), DomainId("healthcare")),
            default_domain=DomainId("finance"),
        )
        assert [p.name for p in missing_default_profiles] == [
            "healthcare",
            "legal",
            ALL_DOMAINS_PROFILE,
        ]
        assert [p.default for p in missing_default_profiles] == [True, False, False]

    def test_resolve_selected_domain(self) -> None:
        available = (DomainId("finance"), DomainId("healthcare"))
        default = DomainId("finance")

        assert resolve_selected_domain(None, available_domains=available, default_domain=default) == DomainId("finance")
        assert resolve_selected_domain("   ", available_domains=available, default_domain=default) == DomainId("finance")
        assert resolve_selected_domain("healthcare", available_domains=available, default_domain=default) == DomainId("healthcare")
        assert resolve_selected_domain(ALL_DOMAINS_PROFILE, available_domains=available, default_domain=default) is None
        assert resolve_selected_domain("tampered", available_domains=available, default_domain=default) == DomainId("finance")
        assert resolve_selected_domain(
            "tampered",
            available_domains=(DomainId("healthcare"), DomainId("legal")),
            default_domain=default,
        ) == DomainId("healthcare")
        assert resolve_selected_domain(
            "custom_domain",
            available_domains=(),
            default_domain=default,
        ) == DomainId("custom_domain")

    async def test_query_engine_list_domains_and_error_fallback(self) -> None:
        evidence = GroundedEvidence(
            query="q",
            chunks=(_sample_chunk(),),
            max_dense_similarity=0.82,
            max_bm25_score=0.45,
            top_rrf_score=0.032,
            thresholds=RelevanceThresholds(),
        )
        fake_corpus = _FakeCorpus(
            evidence,
            domains=(DomainId("finance"), DomainId("healthcare")),
        )
        engine = QueryEngine(cast(Corpus, fake_corpus), _ScriptedProvider([]))
        assert await engine.list_domains() == (DomainId("finance"), DomainId("healthcare"))

        class _GoodRuntime:
            def __init__(self, eng: QueryEngine) -> None:
                self.engine = eng

        assert await _load_available_domains(_GoodRuntime(engine)) == (
            DomainId("finance"),
            DomainId("healthcare"),
        )

        class _BrokenEngine:
            async def list_domains(self) -> tuple[DomainId, ...]:
                raise RuntimeError("db unavailable")

        class _BrokenRuntime:
            engine = _BrokenEngine()

        assert await _load_available_domains(_BrokenRuntime()) == ()

    async def test_corpus_list_domains_filters_by_profile(self) -> None:
        executed: list[tuple[str, tuple[Any, ...]]] = []

        class _FakeCursor:
            async def __aenter__(self) -> _FakeCursor:
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def execute(self, sql: str, params: tuple[Any, ...]) -> None:
                executed.append((sql, params))

            async def fetchall(self) -> list[tuple[Any, ...]]:
                return [("crm",), ("finance",), ("  ",), ("healthcare",)]

        class _FakeConn:
            def cursor(self) -> _FakeCursor:
                return _FakeCursor()

            async def __aenter__(self) -> _FakeConn:
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

        class _FakePool:
            def connection(self) -> _FakeConn:
                return _FakeConn()

        corpus = Corpus(
            cast(Any, _FakePool()),
            _ScriptedProvider([]),
            profile=PROFILES[ProfileName.V3_HARDENED],
        )
        domains = await corpus.list_domains()
        assert domains == (DomainId("crm"), DomainId("finance"), DomainId("healthcare"))
        assert len(executed) == 1
        sql, params = executed[0]
        assert "SELECT DISTINCT domain" in sql
        assert "FROM document_chunks" in sql
        assert "WHERE profile = %s" in sql
        assert params == (ProfileName.V3_HARDENED.value,)


class TestCliHelpers:
    def test_load_pdf_sources_file_dir_and_errors(self, tmp_path: pathlib.Path) -> None:
        pdf_a = tmp_path / "a_report.pdf"
        pdf_b = tmp_path / "b_report.pdf"
        pdf_a.write_bytes(b"%PDF-1.4 a")
        pdf_b.write_bytes(b"%PDF-1.4 b")
        (tmp_path / "ignore.txt").write_text("not a pdf", encoding="utf-8")

        single = load_pdf_sources(pdf_a, domain="finance")
        assert len(single) == 1
        assert single[0].doc_id == DocId("a_report")

        batch = load_pdf_sources(tmp_path, domain="finance")
        assert [str(s.doc_id) for s in batch] == ["a_report", "b_report"]

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(ValueError, match="No PDF files"):
            load_pdf_sources(empty_dir, domain="finance")

        with pytest.raises(FileNotFoundError):
            load_pdf_sources(tmp_path / "missing.pdf", domain="finance")

    def test_cli_ingest_missing_path_exits_nonzero(self, tmp_path: pathlib.Path) -> None:
        runner = CliRunner()
        result = runner.invoke(cli_app, ["ingest", str(tmp_path / "nope.pdf")])
        assert result.exit_code == 1
        assert "Path does not exist" in result.output

    def test_cli_help_preserves_existing_output_files(self, tmp_path: pathlib.Path) -> None:
        stale_output = tmp_path / "results.md"
        stale_output.write_text("keep", encoding="utf-8")

        result = CliRunner().invoke(cli_app, ["eval", "--output", str(stale_output), "--help"])

        assert result.exit_code == 0
        assert stale_output.read_text(encoding="utf-8") == "keep"

    def test_cli_eval_clears_stale_output_files_on_invalid_profile(
        self, tmp_path: pathlib.Path
    ) -> None:
        stale_output = tmp_path / "results.md"
        stale_cases = tmp_path / "cases.jsonl"
        stale_output.write_text("stale results", encoding="utf-8")
        stale_cases.write_text('{"stale": true}\n', encoding="utf-8")

        result = CliRunner().invoke(
            cli_app,
            [
                "eval",
                "--profiles",
                "not_a_profile",
                "--output",
                str(stale_output),
                "--cases-output",
                str(stale_cases),
            ],
        )

        assert result.exit_code == 1
        assert not stale_output.exists()
        assert not stale_cases.exists()

    def test_cli_ingest_surfaces_parser_breakdown_fallback_flag_and_errors(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdf_path = tmp_path / "sample.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 sample")
        captured: dict[str, Any] = {}

        async def _fake_run_ingest(
            sources: Any,
            *,
            profile: ProfileName,
            force: bool,
            parse_cache_dir: pathlib.Path | None,
            enable_vlm: bool,
            allow_fallback_parser: bool = False,
            total_documents: int | None = None,
            continue_on_error: bool = True,
            on_progress: Any = None,
            hnsw_index: HnswIndexMode = HnswIndexMode.KEEP,
            maintenance_work_mem: str | None = None,
            settings: AppSettings,
        ) -> dict[str, Any]:
            _ = (
                list(sources),
                profile,
                force,
                parse_cache_dir,
                enable_vlm,
                total_documents,
                continue_on_error,
                on_progress,
                hnsw_index,
                maintenance_work_mem,
                settings,
            )
            captured["allow_fallback_parser"] = allow_fallback_parser
            return {
                "profile": profile.value,
                "total_documents": 1,
                "total_indexed_pages": 2,
                "total_quarantined_pages": 0,
                "total_failed_documents": 0,
                "parser_breakdown": {"pymupdf_pdfplumber": 2},
                "documents": [
                    {
                        "doc_id": "sample",
                        "indexed_pages": 2,
                        "quarantined_pages": 0,
                        "skipped_idempotent": False,
                        "quarantine_breakdown": {},
                        "parser_breakdown": {"pymupdf_pdfplumber": 2},
                    }
                ],
            }

        monkeypatch.setattr(cli_module, "_run_ingest", _fake_run_ingest)
        runner = CliRunner()
        result = runner.invoke(
            cli_app,
            ["ingest", str(pdf_path), "--allow-fallback-parser"],
        )
        assert result.exit_code == 0
        assert captured["allow_fallback_parser"] is True
        assert "PyMuPDF+pdfplumber fallback" in result.output
        assert '"parser_breakdown"' in result.output
        assert '"pymupdf_pdfplumber": 2' in result.output

        async def _failing_run_ingest(*args: Any, **kwargs: Any) -> dict[str, Any]:
            _ = (args, kwargs)
            raise ParserUnavailableError("Docling is not installed.")

        monkeypatch.setattr(cli_module, "_run_ingest", _failing_run_ingest)
        failed = runner.invoke(cli_app, ["ingest", str(pdf_path)])
        assert failed.exit_code == 1
        assert "Docling is not installed." in failed.output

    def test_discover_pdf_paths_recursive_and_skips_dotfiles(self, tmp_path: pathlib.Path) -> None:
        (tmp_path / "top.pdf").write_bytes(b"%PDF-top")
        (tmp_path / ".hidden.pdf").write_bytes(b"%PDF-hidden")
        nested = tmp_path / "sub" / "deep"
        nested.mkdir(parents=True)
        (nested / "nested.pdf").write_bytes(b"%PDF-nested")
        hidden_dir = tmp_path / ".cache"
        hidden_dir.mkdir()
        (hidden_dir / "ignored.pdf").write_bytes(b"%PDF-ignored")

        recursive_paths = discover_pdf_paths(tmp_path, recursive=True)
        assert [p.name for p in recursive_paths] == ["nested.pdf", "top.pdf"]

        flat_paths = discover_pdf_paths(tmp_path, recursive=False)
        assert [p.name for p in flat_paths] == ["top.pdf"]

    def test_discover_pdf_paths_rejects_duplicate_stems(self, tmp_path: pathlib.Path) -> None:
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        (tmp_path / "a" / "report.pdf").write_bytes(b"%PDF-a")
        (tmp_path / "b" / "report.pdf").write_bytes(b"%PDF-b")

        with pytest.raises(ValueError, match="same doc_id"):
            discover_pdf_paths(tmp_path, recursive=True)

        (tmp_path / "top.pdf").write_bytes(b"%PDF-top")
        assert [p.name for p in discover_pdf_paths(tmp_path, recursive=False)] == ["top.pdf"]

    def test_write_failures_manifest_clears_stale_file_without_failures(
        self, tmp_path: pathlib.Path
    ) -> None:
        manifest = tmp_path / "failures.jsonl"
        manifest.write_text('{"doc_id": "stale"}\n', encoding="utf-8")

        cli_module._write_failures_manifest(
            manifest,
            domain="finance",
            documents=[{"doc_id": "ok", "indexed_pages": 1}],
        )
        assert not manifest.exists()

        cli_module._write_failures_manifest(
            manifest,
            domain="finance",
            documents=[{"doc_id": "bad", "error": "boom"}],
        )
        assert json.loads(manifest.read_text(encoding="utf-8")) == {
            "doc_id": "bad",
            "domain": "finance",
            "error": "boom",
        }

    def test_cli_ingest_clears_stale_manifest_when_discovery_fails(
        self, tmp_path: pathlib.Path
    ) -> None:
        manifest = tmp_path / "failures.jsonl"
        manifest.write_text('{"doc_id": "stale"}\n', encoding="utf-8")

        result = CliRunner().invoke(
            cli_app,
            [
                "ingest",
                str(tmp_path / "missing.pdf"),
                "--failures-output",
                str(manifest),
            ],
        )

        assert result.exit_code == 1
        assert "Error:" in result.output
        assert not manifest.exists()

    def test_cli_ingest_surfaces_provider_error_in_fail_fast(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdf_path = tmp_path / "sample.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 sample")

        async def _provider_failing_run_ingest(*args: Any, **kwargs: Any) -> dict[str, Any]:
            _ = (args, kwargs)
            raise ProviderError(
                "rate limited",
                kind=ProviderErrorKind.RATE_LIMITED,
                retryable=True,
                status_code=429,
            )

        monkeypatch.setattr(cli_module, "_run_ingest", _provider_failing_run_ingest)
        manifest = tmp_path / "failures.jsonl"
        manifest.write_text('{"doc_id": "stale"}\n', encoding="utf-8")
        result = CliRunner().invoke(
            cli_app,
            [
                "ingest",
                str(pdf_path),
                "--fail-fast",
                "--failures-output",
                str(manifest),
            ],
        )

        assert result.exit_code == 1
        assert "Error: rate limited" in result.output
        assert not manifest.exists()

    def test_iter_pdf_sources_reads_lazily_one_file_at_a_time(self, tmp_path: pathlib.Path) -> None:
        pdf_a = tmp_path / "a.pdf"
        pdf_b = tmp_path / "b.pdf"
        pdf_a.write_bytes(b"%PDF-a")
        pdf_b.write_bytes(b"%PDF-b")

        it = iter_pdf_sources([pdf_a, pdf_b], domain="finance")
        first = next(it)
        assert isinstance(first, PdfSource)
        assert first.doc_id == DocId("a")
        assert first.raw_bytes == b"%PDF-a"

        # Mutate second file after first yield to prove it was not eagerly read up front
        pdf_b.write_bytes(b"%PDF-b-updated")
        second = next(it)
        assert isinstance(second, PdfSource)
        assert second.doc_id == DocId("b")
        assert second.raw_bytes == b"%PDF-b-updated"

    def test_iter_pdf_sources_yields_read_failure_and_continues(
        self, tmp_path: pathlib.Path
    ) -> None:
        missing = tmp_path / "missing.pdf"
        readable = tmp_path / "good.pdf"
        readable.write_bytes(b"%PDF-good")

        items = list(iter_pdf_sources([missing, readable], domain="finance"))

        assert len(items) == 2
        assert isinstance(items[0], PdfReadFailure)
        assert items[0].doc_id == DocId("missing")
        assert isinstance(items[0].cause, FileNotFoundError)
        assert isinstance(items[1], PdfSource)
        assert items[1].doc_id == DocId("good")
        assert items[1].raw_bytes == b"%PDF-good"

    def test_iter_pdf_sources_yields_read_failure_for_zero_byte_pdf(
        self, tmp_path: pathlib.Path
    ) -> None:
        empty_pdf = tmp_path / "empty.pdf"
        empty_pdf.write_bytes(b"")
        readable = tmp_path / "good.pdf"
        readable.write_bytes(b"%PDF-good")

        items = list(iter_pdf_sources([empty_pdf, readable], domain="healthcare"))

        assert len(items) == 2
        assert isinstance(items[0], PdfReadFailure)
        assert items[0].doc_id == DocId("empty")
        assert isinstance(items[0].cause, ValueError)
        assert "raw_bytes must be non-empty" in str(items[0].cause)
        assert isinstance(items[1], PdfSource)
        assert items[1].doc_id == DocId("good")

    def test_cli_ingest_writes_failures_manifest_and_emits_progress_to_stderr(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        nested = tmp_path / "pdfs" / "batch1"
        nested.mkdir(parents=True)
        (nested / "ok.pdf").write_bytes(b"%PDF-ok")
        (nested / "bad.pdf").write_bytes(b"%PDF-bad")
        failures_file = tmp_path / "out" / "failures.jsonl"
        captured: dict[str, Any] = {}

        async def _fake_run_ingest(
            sources: Any,
            *,
            profile: ProfileName,
            force: bool,
            parse_cache_dir: pathlib.Path | None,
            enable_vlm: bool,
            allow_fallback_parser: bool = False,
            total_documents: int | None = None,
            continue_on_error: bool = True,
            on_progress: Any = None,
            hnsw_index: HnswIndexMode = HnswIndexMode.KEEP,
            maintenance_work_mem: str | None = None,
            settings: AppSettings,
        ) -> dict[str, Any]:
            _ = (
                profile,
                force,
                parse_cache_dir,
                enable_vlm,
                allow_fallback_parser,
                hnsw_index,
                maintenance_work_mem,
                settings,
            )
            captured["is_iterator"] = not isinstance(sources, list)
            captured["total_documents"] = total_documents
            captured["continue_on_error"] = continue_on_error
            doc_ids = [str(src.doc_id) for src in sources]
            captured["doc_ids"] = doc_ids
            if on_progress is not None:
                on_progress("[1/2] bad failed (ProviderError: 503)")
                on_progress("[2/2] ok indexed=1 quarantined=0")
            return {
                "profile": profile.value,
                "total_documents": 2,
                "total_indexed_pages": 1,
                "total_quarantined_pages": 0,
                "total_failed_documents": 1,
                "parser_breakdown": {"docling": 1},
                "documents": [
                    {
                        "doc_id": "bad",
                        "indexed_pages": 0,
                        "quarantined_pages": 0,
                        "skipped_idempotent": False,
                        "quarantine_breakdown": {},
                        "parser_breakdown": {},
                        "error": "ProviderError: 503",
                    },
                    {
                        "doc_id": "ok",
                        "indexed_pages": 1,
                        "quarantined_pages": 0,
                        "skipped_idempotent": False,
                        "quarantine_breakdown": {},
                        "parser_breakdown": {"docling": 1},
                    },
                ],
            }

        monkeypatch.setattr(cli_module, "_run_ingest", _fake_run_ingest)
        runner = CliRunner()
        result = runner.invoke(
            cli_app,
            [
                "ingest",
                str(tmp_path / "pdfs"),
                "--domain",
                "legal",
                "--failures-output",
                str(failures_file),
            ],
        )

        assert result.exit_code == 0
        assert captured["is_iterator"] is True
        assert captured["total_documents"] == 2
        assert captured["continue_on_error"] is True
        assert captured["doc_ids"] == ["bad", "ok"]
        assert "[1/2] bad failed (ProviderError: 503)" in result.stderr
        assert "[2/2] ok indexed=1 quarantined=0" in result.stderr

        lines = failures_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0]) == {
            "doc_id": "bad",
            "domain": "legal",
            "error": "ProviderError: 503",
        }

    def test_cli_preparse_happy_path_missing_cache_and_failures_manifest(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdf_ok = tmp_path / "ok.pdf"
        pdf_bad = tmp_path / "bad.pdf"
        pdf_ok.write_bytes(b"%PDF-ok")
        pdf_bad.write_bytes(b"%PDF-bad")
        cache_dir = tmp_path / "parse_cache"
        failures_file = tmp_path / "preparse_failures.jsonl"

        monkeypatch.setenv("PARSE_CACHE_DIR", "")
        runner = CliRunner()
        missing_cache = runner.invoke(cli_app, ["preparse", str(tmp_path)])
        assert missing_cache.exit_code == 1
        assert "--parse-cache-dir" in missing_cache.output

        captured: dict[str, Any] = {}

        def _fake_preparse_pdfs(
            pdf_paths: Sequence[pathlib.Path],
            *,
            cache_dir: pathlib.Path,
            workers: int = 1,
            force: bool = False,
            continue_on_error: bool = True,
            ocr_mode: Any = None,
            batch_size: int = 16,
            on_progress: Any = None,
        ) -> PreparseReport:
            captured["doc_ids"] = [p.stem for p in pdf_paths]
            captured["cache_dir"] = cache_dir
            captured["workers"] = workers
            captured["force"] = force
            captured["continue_on_error"] = continue_on_error
            captured["ocr_mode"] = ocr_mode
            captured["batch_size"] = batch_size
            if on_progress is not None:
                on_progress("[1/2] bad failed (ValueError: bad pdf)")
                on_progress("[2/2] ok parsed pages=3 (OCR)")
            return PreparseReport(
                cache_dir=str(cache_dir),
                workers=workers,
                ocr_mode=ocr_mode,
                batch_size=batch_size,
                documents=(
                    PreparseDocumentResult(
                        doc_id=DocId("bad"),
                        source_path=str(pdf_bad),
                        status="failed",
                        error="ValueError: bad pdf",
                    ),
                    PreparseDocumentResult(
                        doc_id=DocId("ok"),
                        source_path=str(pdf_ok),
                        status="parsed",
                        page_count=3,
                        ocr_used=True,
                    ),
                ),
            )

        monkeypatch.setattr(cli_module, "preparse_pdfs", _fake_preparse_pdfs)
        result = runner.invoke(
            cli_app,
            [
                "preparse",
                str(tmp_path),
                "--parse-cache-dir",
                str(cache_dir),
                "--workers",
                "3",
                "--ocr",
                "auto",
                "--batch-size",
                "16",
                "--failures-output",
                str(failures_file),
            ],
        )

        assert result.exit_code == 0
        assert captured["doc_ids"] == ["bad", "ok"]
        assert captured["cache_dir"] == cache_dir
        assert captured["workers"] == 3
        assert str(captured["ocr_mode"]) == "auto"
        assert captured["batch_size"] == 16
        payload = json.loads(result.stdout)
        assert payload["ocr_mode"] == "auto"
        assert payload["batch_size"] == 16
        assert payload["parsed_documents"] == 1
        assert payload["ocr_documents"] == 1
        assert payload["failed_documents"] == 1
        assert payload["total_pages"] == 3
        assert payload["documents"][1]["ocr_used"] is True

        lines = failures_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0]) == {
            "doc_id": "bad",
            "error": "ValueError: bad pdf",
        }

    def test_cli_ingest_hnsw_modes_and_invalid_maintenance_work_mem(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdf_path = tmp_path / "sample.pdf"
        pdf_path.write_bytes(b"%PDF-sample")
        runner = CliRunner()

        bad_mem = runner.invoke(
            cli_app,
            [
                "ingest",
                str(pdf_path),
                "--hnsw-index",
                "defer",
                "--maintenance-work-mem",
                "512MB; DROP TABLE document_chunks",
            ],
        )
        assert bad_mem.exit_code == 1
        assert "Invalid maintenance_work_mem" in bad_mem.output

        captured: dict[str, Any] = {}

        async def _fake_run_ingest(
            sources: Any,
            *,
            profile: ProfileName,
            force: bool,
            parse_cache_dir: pathlib.Path | None,
            enable_vlm: bool,
            allow_fallback_parser: bool = False,
            total_documents: int | None = None,
            continue_on_error: bool = True,
            on_progress: Any = None,
            hnsw_index: HnswIndexMode = HnswIndexMode.KEEP,
            maintenance_work_mem: str | None = None,
            settings: AppSettings,
        ) -> dict[str, Any]:
            _ = (
                list(sources),
                profile,
                force,
                parse_cache_dir,
                enable_vlm,
                allow_fallback_parser,
                total_documents,
                continue_on_error,
                on_progress,
                settings,
            )
            captured["hnsw_index"] = hnsw_index
            captured["maintenance_work_mem"] = maintenance_work_mem
            return {
                "profile": profile.value,
                "total_documents": 1,
                "total_indexed_pages": 1,
                "total_quarantined_pages": 0,
                "total_failed_documents": 0,
                "parser_breakdown": {"docling": 1},
                "documents": [],
                "hnsw_index": {
                    "mode": hnsw_index.value,
                    "status": "rebuilt" if hnsw_index == HnswIndexMode.DEFER else "dropped",
                },
            }

        monkeypatch.setattr(cli_module, "_run_ingest", _fake_run_ingest)

        defer_res = runner.invoke(
            cli_app,
            [
                "ingest",
                str(pdf_path),
                "--hnsw-index",
                "defer",
                "--maintenance-work-mem",
                "512MB",
            ],
        )
        assert defer_res.exit_code == 0
        assert captured["hnsw_index"] == HnswIndexMode.DEFER
        assert captured["maintenance_work_mem"] == "512MB"

        skip_res = runner.invoke(
            cli_app,
            ["ingest", str(pdf_path), "--hnsw-index", "skip"],
        )
        assert skip_res.exit_code == 0
        assert captured["hnsw_index"] == HnswIndexMode.SKIP
        assert "hardened-rag rebuild-index" in skip_res.stderr

    def test_cli_rebuild_index_wiring_does_not_require_api_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        captured: dict[str, Any] = {}

        class _DummyPool:
            async def __aenter__(self) -> _DummyPool:
                return self

            async def __aexit__(self, *args: Any) -> None:
                _ = args

        def _fake_make_db_pool(conninfo: str, *, max_size: int, server: bool) -> _DummyPool:
            captured["conninfo"] = conninfo
            captured["max_size"] = max_size
            captured["server"] = server
            return _DummyPool()

        async def _fake_rebuild_vector_index(
            pool: Any,
            *,
            maintenance_work_mem: str | None = None,
            concurrently: bool = False,
            force: bool = False,
        ) -> VectorIndexRebuildResult:
            _ = pool
            captured["maintenance_work_mem"] = maintenance_work_mem
            captured["concurrently"] = concurrently
            captured["force"] = force
            return VectorIndexRebuildResult(
                index_name=HNSW_VECTOR_INDEX_NAME,
                status="rebuilt",
                concurrently=concurrently,
                maintenance_work_mem=maintenance_work_mem,
                elapsed_seconds=0.42,
            )

        monkeypatch.setattr(cli_module, "make_db_pool", _fake_make_db_pool)
        monkeypatch.setattr(cli_module, "rebuild_vector_index", _fake_rebuild_vector_index)

        runner = CliRunner()
        res = runner.invoke(
            cli_app,
            [
                "rebuild-index",
                "--maintenance-work-mem",
                "256MB",
                "--concurrently",
                "--force",
            ],
        )

        assert res.exit_code == 0
        assert captured["max_size"] == 2
        assert captured["server"] is False
        assert captured["maintenance_work_mem"] == "256MB"
        assert captured["concurrently"] is True
        assert captured["force"] is True
        payload = json.loads(res.stdout)
        assert payload["index_name"] == HNSW_VECTOR_INDEX_NAME
        assert payload["status"] == "rebuilt"
        assert payload["concurrently"] is True
        assert payload["maintenance_work_mem"] == "256MB"


class TestDeploymentRuntimeReadiness:
    def test_app_settings_secure_cookies_default_and_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("SECURE_COOKIES", raising=False)
        default_cfg = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert default_cfg.secure_cookies is False

        monkeypatch.setenv("SECURE_COOKIES", "true")
        env_cfg = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert env_cfg.secure_cookies is True

    async def test_create_app_from_env_honors_secure_cookies(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MAGIC_TOKEN", TEST_MAGIC_TOKEN)
        monkeypatch.setenv("SESSION_SECRET", TEST_HMAC_SECRET)
        monkeypatch.setenv("SECURE_COOKIES", "true")

        app = create_app_from_env(mount_ui=False)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver", follow_redirects=False
        ) as client:
            resp = await client.get(f"/?token={TEST_MAGIC_TOKEN}")
            assert resp.status_code == 303
            set_cookie = resp.headers.get("set-cookie", "")
            assert f"{COOKIE_NAME}=" in set_cookie
            assert "Secure" in set_cookie

    def test_make_db_pool_configures_neon_and_server_settings(self) -> None:
        conninfo = "postgresql://user:pass@ep-demo-pooler.us-east-2.aws.neon.tech/neondb?sslmode=require"

        server_pool = make_db_pool(conninfo, max_size=8, server=True)
        assert server_pool.kwargs == {"prepare_threshold": None}
        assert server_pool.min_size == 0
        assert server_pool.max_size == 8
        assert server_pool.max_idle == 240.0
        assert server_pool._check is AsyncConnectionPool.check_connection

        cli_pool = make_db_pool(conninfo, max_size=12, server=False)
        assert cli_pool.kwargs == {"prepare_threshold": None}
        assert cli_pool.min_size == 4
        assert cli_pool.max_size == 12
        assert cli_pool._check is None

        small_cli_pool = make_db_pool(conninfo, max_size=2, server=False)
        assert small_cli_pool.min_size == 2
        assert small_cli_pool.max_size == 2
