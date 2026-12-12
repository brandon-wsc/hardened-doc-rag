"""Unit tests for QueryEngine (streaming + self-healing + refusal) and AccessGate."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import uuid4

from hardened_doc_rag.access import (
    AccessGate,
    AccessPolicy,
    AuthRejected,
    QuotaPermit,
    QuotaRejected,
    SessionGrant,
)
from hardened_doc_rag.corpus import Corpus
from hardened_doc_rag.providers import _ensure_strict_schema
from hardened_doc_rag.query_engine import IncrementalJsonAnswerExtractor, QueryEngine
from hardened_doc_rag.types import (
    PROFILES,
    VECTOR_DIMENSIONS,
    AnswerDeltaEvent,
    AnsweredOutcome,
    ChatMessage,
    ChunkId,
    CitedAnswer,
    DocId,
    DomainId,
    EmbedPurpose,
    GroundedEvidence,
    ModelCompletionDone,
    ModelStreamChunk,
    ModelTextDelta,
    ProfileName,
    QueryRequest,
    RefusalReason,
    RefusedOutcome,
    RefusedRetrieval,
    RelevanceThresholds,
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
        _ = (messages, json_schema)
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
