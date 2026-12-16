"""Unit tests for QueryEngine (streaming + self-healing + refusal) and AccessGate."""

from __future__ import annotations

import json
import pathlib
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import uuid4

import fitz
import httpx
import pytest

from hardened_doc_rag.access import (
    AccessGate,
    AccessPolicy,
    AuthRejected,
    QuotaPermit,
    QuotaRejected,
    SessionGrant,
)
from hardened_doc_rag.config import AppSettings
from hardened_doc_rag.corpus import Corpus
from hardened_doc_rag.providers import (
    DirectoryPdfPageImageStore,
    OpenRouterReranker,
    _ensure_strict_schema,
    make_page_image_store,
    make_query_visual_reader,
    make_reranker,
)
from hardened_doc_rag.query_engine import IncrementalJsonAnswerExtractor, QueryEngine
from hardened_doc_rag.types import (
    PROFILES,
    VECTOR_DIMENSIONS,
    VISUAL_CONTENT_HEADING,
    AnswerDeltaEvent,
    AnsweredOutcome,
    ChatMessage,
    ChunkId,
    ChunkReranker,
    CitedAnswer,
    DocId,
    DomainId,
    EmbedPurpose,
    GroundedEvidence,
    ModelCompletionDone,
    ModelStreamChunk,
    ModelTextDelta,
    PageImageStore,
    ProfileName,
    QueryRequest,
    QueryVisualReader,
    RefusalReason,
    RefusedOutcome,
    RefusedRetrieval,
    RelevanceThresholds,
    RerankResult,
    RetrievalDecision,
    RetryResetEvent,
    ScoredChunk,
    SearchFilter,
    Vector,
)


class _FakeProvider:
    """Scripted ModelProvider returning pre-canned JSON stream payloads per attempt."""

    def __init__(self, payloads: list[str]) -> None:
        self._payloads = list(payloads)
        self.stream_calls = 0
        self.captured_messages: list[list[ChatMessage]] = []

    @property
    def dimensions(self) -> int:
        return VECTOR_DIMENSIONS

    async def embed(self, texts: Sequence[str], *, purpose: EmbedPurpose) -> list[Vector]:
        _ = purpose
        return [(0.0,) * VECTOR_DIMENSIONS for _ in texts]

    async def stream_structured(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any],
    ) -> AsyncIterator[ModelStreamChunk]:
        _ = json_schema
        self.captured_messages.append(list(messages))
        raw = self._payloads[self.stream_calls]
        self.stream_calls += 1
        step = 11
        for idx in range(0, len(raw), step):
            yield ModelTextDelta(delta=raw[idx : idx + step])
        yield ModelCompletionDone(raw_json=raw, input_tokens=100, output_tokens=40)


class _StubCorpus:
    def __init__(self, decision: RetrievalDecision, profile_name: ProfileName = ProfileName.V3_HARDENED) -> None:
        self._decision = decision
        self.profile = PROFILES[profile_name]

    async def retrieve(
        self,
        query: str,
        *,
        filters: SearchFilter | None = None,
        top_k: int | None = None,
    ) -> RetrievalDecision:
        _ = (query, filters, top_k)
        return self._decision


def _evidence() -> GroundedEvidence:
    chunk = ScoredChunk(
        chunk_id=ChunkId(uuid4()),
        doc_id=DocId("10k_2024"),
        page_number=12,
        domain=DomainId("finance"),
        has_table=True,
        content="| Segment | Margin |\n| --- | --- |\n| Cloud | 31.4% |",
        dense_similarity=0.78,
        bm25_score=0.42,
        rrf_score=0.032,
    )
    return GroundedEvidence(
        query="What was Cloud operating margin?",
        chunks=(chunk,),
        max_dense_similarity=0.78,
        max_bm25_score=0.42,
        top_rrf_score=0.032,
        thresholds=RelevanceThresholds(),
    )


class TestIncrementalJsonAnswerExtractor:
    def test_extracts_escaped_answer_prose_incrementally(self) -> None:
        raw = r'{"answer": "Cloud margin was 31.4%\n\"verified\".", "citations": [{"doc_id": "10k_2024"}]}'
        extractor = IncrementalJsonAnswerExtractor()
        pieces = [extractor.feed(raw[i : i + 5]) for i in range(0, len(raw), 5)]
        assert "".join(pieces) == 'Cloud margin was 31.4%\n"verified".'

    def test_malformed_unicode_escape_does_not_crash_stream(self) -> None:
        raw = r'{"answer": "Bad \uZZZZ escape", "citations": []}'
        extractor = IncrementalJsonAnswerExtractor()
        assert extractor.feed(raw) == r"Bad \uZZZZ escape"


class TestStrictJsonSchema:
    def test_strict_schema_requires_all_properties_including_nullable(self) -> None:
        strict = _ensure_strict_schema(CitedAnswer.model_json_schema())
        assert strict["additionalProperties"] is False
        assert set(strict["required"]) == set(strict["properties"].keys())
        assert "confidence_note" in strict["required"]
        citation_def = strict["$defs"]["Citation"]
        assert citation_def["additionalProperties"] is False
        assert set(citation_def["required"]) == set(citation_def["properties"].keys())


class TestQueryEngine:
    async def test_refused_retrieval_never_calls_llm(self) -> None:
        refused = RefusedRetrieval(
            query="Best pasta recipe?",
            reason=RefusalReason.BELOW_RELEVANCE_THRESHOLD,
            max_dense_similarity=0.12,
            max_bm25_score=0.0,
            top_rrf_score=0.016,
            thresholds=RelevanceThresholds(),
        )
        provider = _FakeProvider([])
        engine = QueryEngine(cast(Corpus, _StubCorpus(refused)), provider)

        outcome = await engine.ask(QueryRequest(query="Best pasta recipe?")).collect()
        assert isinstance(outcome, RefusedOutcome)
        assert outcome.reason == RefusalReason.BELOW_RELEVANCE_THRESHOLD
        assert provider.stream_calls == 0

    async def test_self_healing_retry_emits_reset_and_succeeds(self) -> None:
        bad_json = (
            '{"answer": "Cloud margin was 31.4%.", '
            '"citations": [{"doc_id": "10k_2024", "page_number": 99, "quote": "Cloud 31.4%"}]}'
        )
        good_json = (
            '{"answer": "Cloud margin was 31.4%.", '
            '"citations": [{"doc_id": "10k_2024", "page_number": 12, "quote": "Cloud 31.4%"}]}'
        )
        provider = _FakeProvider([bad_json, good_json])
        engine = QueryEngine(cast(Corpus, _StubCorpus(_evidence())), provider)

        events = [event async for event in engine.ask(QueryRequest(query="What was Cloud margin?"))]
        resets = [e for e in events if isinstance(e, RetryResetEvent)]
        deltas_attempt_2 = [e.text_delta for e in events if isinstance(e, AnswerDeltaEvent) and e.attempt == 2]
        terminal = events[-1]

        assert len(resets) == 1
        assert resets[0].next_attempt == 2
        assert "".join(deltas_attempt_2) == "Cloud margin was 31.4%."
        assert isinstance(terminal, AnsweredOutcome)
        assert terminal.attempts_used == 2
        assert terminal.answer.citations[0].page_number == 12


class TestAccessGate:
    def test_magic_link_cookie_roundtrip_and_tamper_rejection(self) -> None:
        now = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
        policy = AccessPolicy(
            magic_token="test-magic-token-0000",
            hmac_secret="a" * 32,
            session_ttl_seconds=3600,
        )
        gate = AccessGate(policy, clock=lambda: now)

        assert isinstance(gate.exchange_magic_link("wrong-token"), AuthRejected)
        grant = gate.exchange_magic_link("test-magic-token-0000")
        assert isinstance(grant, SessionGrant)

        verified = gate.verify_cookie(grant.signed_cookie_value)
        assert not isinstance(verified, AuthRejected)
        assert verified.session_id == grant.identity.session_id

        tampered = grant.signed_cookie_value[:-4] + "0000"
        assert isinstance(gate.verify_cookie(tampered), AuthRejected)

    def test_sliding_window_and_daily_budget(self) -> None:
        current = [datetime(2026, 12, 12, 12, 0, tzinfo=UTC)]
        policy = AccessPolicy(
            magic_token="test-magic-token-0000",
            hmac_secret="a" * 32,
            per_session_limit=2,
            window_seconds=600,
            daily_global_budget=3,
        )
        gate = AccessGate(policy, clock=lambda: current[0])
        grant = gate.exchange_magic_link("test-magic-token-0000")
        assert isinstance(grant, SessionGrant)
        sid = grant.identity.session_id

        assert isinstance(gate.authorize_turn(sid), QuotaPermit)
        assert isinstance(gate.authorize_turn(sid), QuotaPermit)
        rejected = gate.authorize_turn(sid)
        assert isinstance(rejected, QuotaRejected)
        assert rejected.scope == "session_window"

        # Advance past window -> 3rd turn succeeds, 4th hits global daily cap
        current[0] = current[0] + timedelta(seconds=601)
        assert isinstance(gate.authorize_turn(sid), QuotaPermit)
        daily_cap = gate.authorize_turn(sid)
        assert isinstance(daily_cap, QuotaRejected)
        assert daily_cap.scope == "daily_budget"


class _FakeDbCursor:
    def __init__(self, rows: list[tuple[Any, ...]], captured_params: list[tuple[Any, ...]]) -> None:
        self._rows = rows
        self._captured_params = captured_params

    async def __aenter__(self) -> _FakeDbCursor:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        _ = sql
        self._captured_params.append(params)

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _FakeDbConnection:
    def __init__(self, rows: list[tuple[Any, ...]], captured_params: list[tuple[Any, ...]]) -> None:
        self._rows = rows
        self._captured_params = captured_params

    def cursor(self) -> _FakeDbCursor:
        return _FakeDbCursor(self._rows, self._captured_params)


class _FakeDbPool:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows
        self.captured_params: list[tuple[Any, ...]] = []

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_FakeDbConnection]:
        yield _FakeDbConnection(self._rows, self.captured_params)


class _FakeReranker:
    def __init__(
        self,
        results: list[RerankResult] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._results = results or []
        self._error = error
        self.calls: list[tuple[str, list[str], int]] = []

    @property
    def model_id(self) -> str:
        return "fake/rerank"

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int,
    ) -> list[RerankResult]:
        self.calls.append((query, list(documents), top_n))
        if self._error is not None:
            raise self._error
        return list(self._results)


def _sql_row(
    *,
    doc_id: str,
    page: int,
    content: str,
    dense: float,
    bm25: float,
    rrf: float,
    dense_rank: int | None = 1,
    lexical_rank: int | None = 1,
) -> tuple[Any, ...]:
    return (
        uuid4(),
        doc_id,
        page,
        "finance",
        True,
        content,
        dense,
        bm25,
        dense_rank,
        lexical_rank,
        rrf,
    )


class TestOpenRouterReranker:
    async def test_rerank_sends_expected_payload_and_filters_results(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("Authorization")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 1, "relevance_score": 0.41},
                        {"index": 99, "relevance_score": 0.99},
                        {"index": -1, "relevance_score": 0.98},
                        {"index": 2, "relevance_score": 0.95},
                        {"index": 2, "relevance_score": 0.50},
                        {"index": 0, "relevance_score": 0.72},
                    ]
                },
            )

        reranker = OpenRouterReranker(
            api_key="sk-test-key",
            base_url="https://openrouter.ai/api/v1/",
            rerank_model="cohere/rerank-5-fast",
            retry_base_seconds=0.0,
            transport=httpx.MockTransport(handler),
        )
        assert isinstance(reranker, ChunkReranker)

        results = await reranker.rerank(
            "What was Cloud margin?",
            ["doc-a", "doc-b", "doc-c"],
            top_n=2,
        )

        assert captured["url"] == "https://openrouter.ai/api/v1/rerank"
        assert captured["auth"] == "Bearer sk-test-key"
        assert captured["body"] == {
            "model": "cohere/rerank-5-fast",
            "query": "What was Cloud margin?",
            "documents": ["doc-a", "doc-b", "doc-c"],
            "top_n": 2,
        }
        assert results == [
            RerankResult(index=2, relevance_score=0.95),
            RerankResult(index=0, relevance_score=0.72),
            RerankResult(index=1, relevance_score=0.41),
        ]

    async def test_rerank_retries_transient_429_and_succeeds(self) -> None:
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            _ = request
            attempts += 1
            if attempts < 3:
                return httpx.Response(429, text="rate limited")
            return httpx.Response(
                200,
                json={"results": [{"index": 0, "relevance_score": 0.88}]},
            )

        reranker = OpenRouterReranker(
            api_key="sk-test-key",
            base_url="https://openrouter.ai/api/v1",
            rerank_model="cohere/rerank-5-fast",
            max_retries=3,
            retry_base_seconds=0.0,
            transport=httpx.MockTransport(handler),
        )
        results = await reranker.rerank("margin", ["doc-a"], top_n=1)

        assert attempts == 3
        assert results == [RerankResult(index=0, relevance_score=0.88)]

    async def test_rerank_wraps_errors_without_leaking_httpx_types(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            _ = request
            return httpx.Response(503, text="service unavailable")

        reranker = OpenRouterReranker(
            api_key="sk-test-key",
            base_url="https://openrouter.ai/api/v1",
            rerank_model="cohere/rerank-5-fast",
            max_retries=1,
            retry_base_seconds=0.0,
            transport=httpx.MockTransport(handler),
        )
        with pytest.raises(RuntimeError, match="HTTP 503") as exc_info:
            await reranker.rerank("margin", ["doc-a"], top_n=1)
        assert not isinstance(exc_info.value, httpx.HTTPError)

    def test_make_reranker_respects_config_presence(self) -> None:
        assert make_reranker(AppSettings(openai_api_key="", rerank_model="cohere/rerank-5-fast")) is None
        assert make_reranker(AppSettings(openai_api_key="sk-key", rerank_model="")) is None
        configured = make_reranker(
            AppSettings(openai_api_key="sk-key", rerank_model="cohere/rerank-5-fast")
        )
        assert isinstance(configured, OpenRouterReranker)
        assert configured.model_id == "cohere/rerank-5-fast"


class TestCorpusReranking:
    async def test_ood_query_refuses_without_calling_reranker(self) -> None:
        rows = [
            _sql_row(doc_id="10k", page=1, content="irrelevant", dense=0.12, bm25=0.0, rrf=0.016),
        ]
        pool = _FakeDbPool(rows)
        reranker = _FakeReranker([RerankResult(index=0, relevance_score=0.99)])
        corpus = Corpus(
            pool,
            _FakeProvider([]),
            profile=PROFILES[ProfileName.V3_HARDENED],
            reranker=reranker,
        )

        decision = await corpus.retrieve("Best pasta recipe?", top_k=5)

        assert isinstance(decision, RefusedRetrieval)
        assert decision.reason == RefusalReason.BELOW_RELEVANCE_THRESHOLD
        assert len(reranker.calls) == 0

    async def test_v3_hardened_reranks_candidate_pool_and_preserves_gate_scores(self) -> None:
        rows = [
            _sql_row(doc_id="10k", page=1, content="chunk-0", dense=0.81, bm25=0.45, rrf=0.032),
            _sql_row(doc_id="10k", page=2, content="chunk-1", dense=0.62, bm25=0.20, rrf=0.029),
            _sql_row(doc_id="10k", page=3, content="chunk-2", dense=0.55, bm25=0.10, rrf=0.025),
        ]
        pool = _FakeDbPool(rows)
        reranker = _FakeReranker(
            [
                RerankResult(index=2, relevance_score=0.97),
                RerankResult(index=0, relevance_score=0.84),
                RerankResult(index=1, relevance_score=0.12),
            ]
        )
        thresholds = RelevanceThresholds()
        corpus = Corpus(
            pool,
            _FakeProvider([]),
            thresholds=thresholds,
            profile=PROFILES[ProfileName.V3_HARDENED],
            reranker=reranker,
        )

        decision = await corpus.retrieve("What was Cloud margin?", top_k=2)

        assert isinstance(decision, GroundedEvidence)
        # top_k=2 -> candidate_k=24 -> sql_limit=48
        assert pool.captured_params[0][-1] == 48
        assert reranker.calls == [("What was Cloud margin?", ["chunk-0", "chunk-1", "chunk-2"], 2)]
        assert [c.content for c in decision.chunks] == ["chunk-2", "chunk-0"]
        assert [c.rerank_score for c in decision.chunks] == [0.97, 0.84]
        assert decision.max_dense_similarity == 0.81
        assert decision.max_bm25_score == 0.45
        assert decision.top_rrf_score == 0.032
        assert decision.thresholds == thresholds
        assert decision.gate_bypassed is False

    async def test_v2_hybrid_table_never_invokes_reranker(self) -> None:
        rows = [
            _sql_row(doc_id="10k", page=1, content="chunk-0", dense=0.81, bm25=0.45, rrf=0.032),
            _sql_row(doc_id="10k", page=2, content="chunk-1", dense=0.62, bm25=0.20, rrf=0.029),
        ]
        pool = _FakeDbPool(rows)
        reranker = _FakeReranker([RerankResult(index=1, relevance_score=0.99)])
        corpus = Corpus(
            pool,
            _FakeProvider([]),
            profile=PROFILES[ProfileName.V2_HYBRID_TABLE],
            reranker=reranker,
        )

        decision = await corpus.retrieve("What was Cloud margin?", top_k=2)

        assert isinstance(decision, GroundedEvidence)
        assert pool.captured_params[0][-1] == 2
        assert len(reranker.calls) == 0
        assert [c.content for c in decision.chunks] == ["chunk-0", "chunk-1"]
        assert all(c.rerank_score is None for c in decision.chunks)

    async def test_reranker_exception_falls_back_to_rrf_top_k(self) -> None:
        rows = [
            _sql_row(doc_id="10k", page=1, content="chunk-0", dense=0.81, bm25=0.45, rrf=0.032),
            _sql_row(doc_id="10k", page=2, content="chunk-1", dense=0.62, bm25=0.20, rrf=0.029),
            _sql_row(doc_id="10k", page=3, content="chunk-2", dense=0.55, bm25=0.10, rrf=0.025),
        ]
        pool = _FakeDbPool(rows)
        reranker = _FakeReranker(error=RuntimeError("rerank service timeout"))
        corpus = Corpus(
            pool,
            _FakeProvider([]),
            profile=PROFILES[ProfileName.V3_HARDENED],
            reranker=reranker,
        )

        decision = await corpus.retrieve("What was Cloud margin?", top_k=2)

        assert isinstance(decision, GroundedEvidence)
        assert len(reranker.calls) == 1
        assert [c.content for c in decision.chunks] == ["chunk-0", "chunk-1"]
        assert all(c.rerank_score is None for c in decision.chunks)


class _FakePageImageStore:
    def __init__(
        self,
        pages: dict[tuple[str, int], bytes],
        *,
        visual_pages: set[tuple[str, int]] | None = None,
    ) -> None:
        self._pages = dict(pages)
        self._visual_pages = set(visual_pages) if visual_pages is not None else set()
        self.requested: list[tuple[str, int]] = []

    def has_visual_elements(self, doc_id: str, page_number: int) -> bool:
        return (doc_id, page_number) in self._visual_pages

    def load_page_png(self, doc_id: str, page_number: int) -> bytes | None:
        self.requested.append((doc_id, page_number))
        return self._pages.get((doc_id, page_number))


class _FakeQueryVisualReader:
    def __init__(
        self,
        response: str = "Chart peak occurred in Q3 2024 at 42.5%.",
        *,
        error: Exception | None = None,
    ) -> None:
        self._response = response
        self._error = error
        self.calls: list[tuple[str, list[tuple[str, int, bytes]]]] = []

    @property
    def model_id(self) -> str:
        return "fake/query-vlm"

    async def read_visual_pages(
        self,
        *,
        query: str,
        pages: Sequence[tuple[str, int, bytes]],
    ) -> str:
        self.calls.append((query, list(pages)))
        if self._error is not None:
            raise self._error
        return self._response


def _visual_chunk(doc_id: str, page_number: int, body: str = "Figure 1 chart") -> ScoredChunk:
    return ScoredChunk(
        chunk_id=ChunkId(uuid4()),
        doc_id=DocId(doc_id),
        page_number=page_number,
        domain=DomainId("finance"),
        has_table=False,
        content=f"{VISUAL_CONTENT_HEADING}\n\n{body}",
        dense_similarity=0.80,
        bm25_score=0.40,
        rrf_score=0.032,
    )


class TestQueryVisualReading:
    async def test_v3_hardened_reads_visual_pages_injects_context_and_caps_pages(self) -> None:
        chunks = (
            _visual_chunk("doc_a", 2, "Chart A"),
            _visual_chunk("doc_a", 2, "Duplicate page 2 chunk"),
            _visual_chunk("doc_a", 5, "Chart B"),
            _visual_chunk("doc_b", 1, "Chart C"),
        )
        evidence = GroundedEvidence(
            query="When did the margin peak?",
            chunks=chunks,
            max_dense_similarity=0.80,
            max_bm25_score=0.40,
            top_rrf_score=0.032,
            thresholds=RelevanceThresholds(),
        )
        good_json = (
            '{"answer": "Margin peaked in Q3 2024 at 42.5%.", '
            '"citations": [{"doc_id": "doc_a", "page_number": 2, "quote": "Q3 2024 at 42.5%"}]}'
        )
        provider = _FakeProvider([good_json])
        store = _FakePageImageStore(
            {
                ("doc_a", 2): b"png-a-2",
                ("doc_a", 5): b"png-a-5",
                ("doc_b", 1): b"png-b-1",
            }
        )
        reader = _FakeQueryVisualReader("Observed (doc_a, p.2): peak is 42.5% in Q3 2024.")
        assert isinstance(store, PageImageStore)
        assert isinstance(reader, QueryVisualReader)

        engine = QueryEngine(
            cast(Corpus, _StubCorpus(evidence, ProfileName.V3_HARDENED)),
            provider,
            visual_reader=reader,
            page_image_store=store,
            max_visual_pages=2,
        )
        outcome = await engine.ask(QueryRequest(query="When did the margin peak?")).collect()

        assert isinstance(outcome, AnsweredOutcome)
        assert store.requested == [("doc_a", 2), ("doc_a", 5)]
        assert len(reader.calls) == 1
        assert reader.calls[0] == (
            "When did the margin peak?",
            [("doc_a", 2, b"png-a-2"), ("doc_a", 5, b"png-a-5")],
        )
        system_msg, user_msg = provider.captured_messages[0]
        assert "prefer the direct visual inspection" in system_msg.content
        assert "[Query-Time Visual Inspection of Original Page Images]" in user_msg.content
        assert "Observed (doc_a, p.2): peak is 42.5% in Q3 2024." in user_msg.content

    async def test_never_calls_visual_reader_on_refused_v2_or_pure_text(self) -> None:
        store = _FakePageImageStore({("doc_a", 2): b"png-a-2", ("10k_2024", 12): b"png-12"})
        reader = _FakeQueryVisualReader()

        # 1. RefusedRetrieval (OOD)
        refused = RefusedRetrieval(
            query="Best pasta recipe?",
            reason=RefusalReason.BELOW_RELEVANCE_THRESHOLD,
            max_dense_similarity=0.12,
            max_bm25_score=0.0,
            top_rrf_score=0.016,
            thresholds=RelevanceThresholds(),
        )
        refused_engine = QueryEngine(
            cast(Corpus, _StubCorpus(refused, ProfileName.V3_HARDENED)),
            _FakeProvider([]),
            visual_reader=reader,
            page_image_store=store,
        )
        refused_outcome = await refused_engine.ask(QueryRequest(query="Best pasta recipe?")).collect()
        assert isinstance(refused_outcome, RefusedOutcome)
        assert reader.calls == []

        # 2. V2_HYBRID_TABLE (even with visual chunks)
        visual_evidence = GroundedEvidence(
            query="What is on chart A?",
            chunks=(_visual_chunk("doc_a", 2),),
            max_dense_similarity=0.80,
            max_bm25_score=0.40,
            top_rrf_score=0.032,
            thresholds=RelevanceThresholds(),
        )
        v2_json = (
            '{"answer": "Chart A.", '
            '"citations": [{"doc_id": "doc_a", "page_number": 2, "quote": "Figure 1 chart"}]}'
        )
        v2_engine = QueryEngine(
            cast(Corpus, _StubCorpus(visual_evidence, ProfileName.V2_HYBRID_TABLE)),
            _FakeProvider([v2_json]),
            visual_reader=reader,
            page_image_store=store,
        )
        v2_outcome = await v2_engine.ask(QueryRequest(query="What is on chart A?")).collect()
        assert isinstance(v2_outcome, AnsweredOutcome)
        assert reader.calls == []

        # 3. Pure text chunks (no VISUAL_CONTENT_HEADING) under V3_HARDENED
        text_json = (
            '{"answer": "Cloud margin was 31.4%.", '
            '"citations": [{"doc_id": "10k_2024", "page_number": 12, "quote": "Cloud | 31.4%"}]}'
        )
        text_engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence(), ProfileName.V3_HARDENED)),
            _FakeProvider([text_json]),
            visual_reader=reader,
            page_image_store=store,
        )
        text_outcome = await text_engine.ask(QueryRequest(query="What was Cloud margin?")).collect()
        assert isinstance(text_outcome, AnsweredOutcome)
        assert reader.calls == []

    async def test_visual_reader_exception_fails_open_to_text_chunks(self) -> None:
        evidence = GroundedEvidence(
            query="What is on chart A?",
            chunks=(_visual_chunk("doc_a", 2, "Revenue grew to $50M."),),
            max_dense_similarity=0.80,
            max_bm25_score=0.40,
            top_rrf_score=0.032,
            thresholds=RelevanceThresholds(),
        )
        good_json = (
            '{"answer": "Revenue grew to $50M.", '
            '"citations": [{"doc_id": "doc_a", "page_number": 2, "quote": "Revenue grew to $50M."}]}'
        )
        provider = _FakeProvider([good_json])
        store = _FakePageImageStore({("doc_a", 2): b"png-a-2"})
        reader = _FakeQueryVisualReader(error=RuntimeError("VLM upstream timeout"))

        engine = QueryEngine(
            cast(Corpus, _StubCorpus(evidence, ProfileName.V3_HARDENED)),
            provider,
            visual_reader=reader,
            page_image_store=store,
        )
        outcome = await engine.ask(QueryRequest(query="What is on chart A?")).collect()

        assert isinstance(outcome, AnsweredOutcome)
        assert outcome.answer.answer == "Revenue grew to $50M."
        assert len(reader.calls) == 1
        _, user_msg = provider.captured_messages[0]
        assert "[Query-Time Visual Inspection of Original Page Images]" not in user_msg.content


class TestDirectoryPdfPageImageStore:
    def test_rejects_path_traversal_and_missing_pdfs_and_caches_renders(
        self,
        tmp_path: pathlib.Path,
    ) -> None:
        pdf_dir = tmp_path / "pdfs"
        cache_dir = tmp_path / "cache"
        pdf_dir.mkdir()

        pdf_path = pdf_dir / "sample_report.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Quarterly Chart 2024")
        doc.save(pdf_path)
        doc.close()

        # Place a decoy PDF outside pdf_dir to verify traversal cannot reach it
        decoy = tmp_path / "secret.pdf"
        decoy.write_bytes(pdf_path.read_bytes())

        store = DirectoryPdfPageImageStore(pdf_dir, cache_dir=cache_dir, dpi=72)
        assert isinstance(store, PageImageStore)

        assert store.load_page_png("../secret", 1) is None
        assert store.load_page_png("sub/doc", 1) is None
        assert store.load_page_png(r"sub\doc", 1) is None
        assert store.load_page_png("", 1) is None
        assert store.load_page_png("missing_doc", 1) is None
        assert store.load_page_png("sample_report", 0) is None
        assert store.load_page_png("sample_report", 2) is None

        png_bytes = store.load_page_png("sample_report", 1)
        assert png_bytes is not None
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

        cached_file = cache_dir / "page_pngs" / "sample_report_p1_dpi72.png"
        assert cached_file.is_file()
        assert cached_file.read_bytes() == png_bytes

        # Removing source PDF still serves from disk cache
        pdf_path.unlink()
        assert store.load_page_png("sample_report", 1) == png_bytes

    def test_factory_helpers_respect_config(self, tmp_path: pathlib.Path) -> None:
        assert make_query_visual_reader(AppSettings(openai_api_key="", query_vlm_model="qwen/qwen4-35b-a3b")) is None
        assert make_query_visual_reader(AppSettings(openai_api_key="sk-key", query_vlm_model="")) is None
        reader = make_query_visual_reader(
            AppSettings(openai_api_key="sk-key", query_vlm_model="qwen/qwen4-35b-a3b")
        )
        assert reader is not None
        assert reader.model_id == "qwen/qwen4-35b-a3b"

        assert make_page_image_store(AppSettings(pdf_source_dir=None)) is None
        store = make_page_image_store(AppSettings(pdf_source_dir=None), pdf_dir=tmp_path)
        assert isinstance(store, DirectoryPdfPageImageStore)
