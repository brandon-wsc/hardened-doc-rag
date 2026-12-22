"""Unit tests for QueryEngine (streaming + self-healing + refusal) and AccessGate."""

from __future__ import annotations

import asyncio
import json
import pathlib
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import fitz
import httpx
import pytest
from openai import APIStatusError, APITimeoutError, RateLimitError

from hardened_doc_rag.access import (
    AccessGate,
    AccessPolicy,
    AuthRejected,
    AuthThrottled,
    QuotaPermit,
    QuotaRejected,
    SessionGrant,
    extract_credential_candidate,
)
from hardened_doc_rag.config import AppSettings
from hardened_doc_rag.corpus import Corpus, select_adjacent_page_targets
from hardened_doc_rag.providers import (
    DirectoryPdfPageImageStore,
    OpenAIModelProvider,
    OpenRouterReranker,
    _ensure_strict_schema,
    make_judge_provider,
    make_page_image_store,
    make_provider,
    make_query_visual_reader,
    make_reranker,
)
from hardened_doc_rag.query_engine import (
    CircuitState,
    IncrementalJsonAnswerExtractor,
    ProviderCircuitRegistry,
    QueryEngine,
    _build_grounded_messages,
)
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
    FailedOutcome,
    FailureKind,
    FinishReason,
    GenerationOptions,
    GenerationPolicy,
    GroundedEvidence,
    ModelCompletionDone,
    ModelStreamChunk,
    ModelTextDelta,
    PageImageStore,
    ProfileName,
    ProviderError,
    ProviderErrorKind,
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
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[ModelStreamChunk]:
        _ = (json_schema, options)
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

    @pytest.mark.parametrize(
        "raw",
        [
            '{"answer": null, "citations": []}',
            '{"answer": 42, "citations": []}',
        ],
    )
    def test_aborts_cleanly_when_answer_is_non_string(self, raw: str) -> None:
        extractor = IncrementalJsonAnswerExtractor()
        pieces = [extractor.feed(raw[i : i + 6]) for i in range(0, len(raw), 6)]
        assert "".join(pieces) == ""
        assert extractor.feed(' "trailing"') == ""


class TestStrictJsonSchema:
    def test_strict_schema_requires_all_properties_including_nullable(self) -> None:
        strict = _ensure_strict_schema(CitedAnswer.model_json_schema())
        assert strict["additionalProperties"] is False
        assert set(strict["required"]) == set(strict["properties"].keys())
        assert "confidence_note" in strict["required"]
        citation_def = strict["$defs"]["Citation"]
        assert citation_def["additionalProperties"] is False
        assert set(citation_def["required"]) == set(citation_def["properties"].keys())

    def test_strict_schema_strips_unsupported_validation_keywords(self) -> None:
        strict = _ensure_strict_schema(CitedAnswer.model_json_schema())
        forbidden = {
            "minLength",
            "maxLength",
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "minItems",
            "maxItems",
            "pattern",
            "format",
        }

        def _walk(node: object) -> None:
            if isinstance(node, dict):
                assert forbidden.isdisjoint(node.keys()), f"Found forbidden keys: {forbidden & set(node.keys())}"
                for v in node.values():
                    _walk(v)
            elif isinstance(node, list):
                for item in node:
                    _walk(item)

        _walk(strict)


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

    def test_build_grounded_messages_includes_completeness_instruction(self) -> None:
        messages = _build_grounded_messages(_evidence())
        assert len(messages) == 2
        assert messages[0].role == "system"
        assert "List every distinct finding" in messages[0].content


class _FakeAsyncCompletionStream:
    def __init__(self, items: list[Any]) -> None:
        self._items = items
        self.closed = False

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[Any]:
        for item in self._items:
            if isinstance(item, BaseException):
                raise item
            yield item

    async def close(self) -> None:
        self.closed = True


class _FakeChatCompletions:
    def __init__(self, streams: list[Any]) -> None:
        self._streams = list(streams)
        self.captured_kwargs: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.captured_kwargs.append(kwargs)
        next_item = self._streams.pop(0)
        if isinstance(next_item, BaseException):
            raise next_item
        return next_item


def _make_openai_chunk(
    content: str | None = None,
    *,
    finish_reason: str | None = None,
    usage: tuple[int, int] | None = None,
) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish_reason)],
        usage=(
            SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1])
            if usage is not None
            else None
        ),
    )


def _make_test_openai_provider(
    streams: list[Any],
    *,
    max_consecutive_whitespace: int = 256,
) -> tuple[OpenAIModelProvider, _FakeChatCompletions]:
    provider = OpenAIModelProvider(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        llm_model="test/primary-model",
        embedding_model="test/embed-model",
        dimensions=VECTOR_DIMENSIONS,
        max_consecutive_whitespace=max_consecutive_whitespace,
    )
    fake_completions = _FakeChatCompletions(streams)
    provider._chat_client = cast(Any, SimpleNamespace(chat=SimpleNamespace(completions=fake_completions)))
    return provider, fake_completions


class TestOpenAIModelProvider:
    async def test_runaway_whitespace_circuit_breaker_aborts_early(self) -> None:
        fake_stream = _FakeAsyncCompletionStream(
            [
                _make_openai_chunk('{"answer": "ok'),
                _make_openai_chunk(" " * 10),
                _make_openai_chunk("\n" * 10),
                _make_openai_chunk("should not be read"),
            ]
        )
        provider, _ = _make_test_openai_provider([fake_stream], max_consecutive_whitespace=16)

        with pytest.raises(ProviderError) as exc_info:
            async for _ in provider.stream_structured(
                [ChatMessage(role="user", content="hi")],
                json_schema=CitedAnswer.model_json_schema(),
            ):
                pass

        assert exc_info.value.kind == ProviderErrorKind.RUNAWAY_WHITESPACE
        assert exc_info.value.retryable is True
        assert fake_stream.closed is True

    async def test_maps_finish_reason_length_and_forwards_generation_options(self) -> None:
        fake_stream = _FakeAsyncCompletionStream(
            [
                _make_openai_chunk('{"answer": "partial"', finish_reason="length", usage=(12, 34)),
            ]
        )
        provider, fake_completions = _make_test_openai_provider([fake_stream])

        chunks = [
            chunk
            async for chunk in provider.stream_structured(
                [ChatMessage(role="user", content="hi")],
                json_schema=CitedAnswer.model_json_schema(),
                options=GenerationOptions(temperature=0.2, frequency_penalty=0.2),
            )
        ]

        done = chunks[-1]
        assert isinstance(done, ModelCompletionDone)
        assert done.finish_reason == FinishReason.LENGTH
        assert done.input_tokens == 12
        assert done.output_tokens == 34
        sent = fake_completions.captured_kwargs[0]
        assert sent["temperature"] == 0.2
        assert sent["frequency_penalty"] == 0.2

    @pytest.mark.parametrize(
        ("exc_factory", "expected_kind", "expected_retryable"),
        [
            (
                lambda req: RateLimitError(
                    "rate limit",
                    response=cast(Any, httpx.Response(429, request=req)),
                    body=None,
                ),
                ProviderErrorKind.RATE_LIMITED,
                True,
            ),
            (
                lambda req: APITimeoutError(request=req),
                ProviderErrorKind.TIMEOUT,
                True,
            ),
            (
                lambda req: APIStatusError(
                    "bad request",
                    response=cast(Any, httpx.Response(400, request=req)),
                    body=None,
                ),
                ProviderErrorKind.CLIENT_REJECTED,
                False,
            ),
        ],
    )
    async def test_translates_openai_errors_without_leaking_sdk_types(
        self,
        exc_factory: Callable[[httpx.Request], Exception],
        expected_kind: ProviderErrorKind,
        expected_retryable: bool,
    ) -> None:
        req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
        provider, _ = _make_test_openai_provider([exc_factory(req)])

        with pytest.raises(ProviderError) as exc_info:
            async for _ in provider.stream_structured(
                [ChatMessage(role="user", content="hi")],
                json_schema=CitedAnswer.model_json_schema(),
            ):
                pass

        err = exc_info.value
        assert err.kind == expected_kind
        assert err.retryable is expected_retryable
        assert err.provider_model == "test/primary-model"

    async def test_make_provider_disables_reasoning_while_judge_provider_omits_it(self) -> None:
        settings = AppSettings(
            openai_api_key="test-key",
            llm_model="test/primary",
            judge_model="test/judge",
        )
        primary = make_provider(settings)
        judge = make_judge_provider(settings)

        primary_completions = _FakeChatCompletions(
            [_FakeAsyncCompletionStream([_make_openai_chunk("{}", finish_reason="stop")])]
        )
        judge_completions = _FakeChatCompletions(
            [_FakeAsyncCompletionStream([_make_openai_chunk("{}", finish_reason="stop")])]
        )
        primary._chat_client = cast(Any, SimpleNamespace(chat=SimpleNamespace(completions=primary_completions)))
        judge._chat_client = cast(Any, SimpleNamespace(chat=SimpleNamespace(completions=judge_completions)))

        async for _ in primary.stream_structured(
            [ChatMessage(role="user", content="hi")],
            json_schema=CitedAnswer.model_json_schema(),
        ):
            pass
        async for _ in judge.stream_structured(
            [ChatMessage(role="user", content="hi")],
            json_schema=CitedAnswer.model_json_schema(),
        ):
            pass

        assert primary_completions.captured_kwargs[0]["extra_body"] == {"reasoning": {"effort": "none"}}
        assert "extra_body" not in judge_completions.captured_kwargs[0]

    async def test_stream_structured_emits_empty_delta_heartbeat_on_reasoning_chunks(self) -> None:
        reasoning_chunk = SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=None, reasoning="step 1"), finish_reason=None)],
            usage=None,
        )
        reasoning_content_chunk = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, reasoning_content="step 2"),
                    finish_reason=None,
                )
            ],
            usage=None,
        )
        fake_stream = _FakeAsyncCompletionStream(
            [
                reasoning_chunk,
                reasoning_content_chunk,
                _make_openai_chunk('{"answer": "ok"}', finish_reason="stop"),
            ]
        )
        provider, _ = _make_test_openai_provider([fake_stream])

        chunks = [
            chunk
            async for chunk in provider.stream_structured(
                [ChatMessage(role="user", content="hi")],
                json_schema=CitedAnswer.model_json_schema(),
            )
        ]

        assert chunks[0] == ModelTextDelta(delta="")
        assert chunks[1] == ModelTextDelta(delta="")
        assert chunks[2] == ModelTextDelta(delta='{"answer": "ok"}')
        assert isinstance(chunks[3], ModelCompletionDone)


class _ScriptedStreamProvider:
    """Flexible ModelProvider fake supporting scripted payloads, errors, and delays."""

    def __init__(
        self,
        steps: Sequence[Callable[[GenerationOptions | None], AsyncIterator[ModelStreamChunk]]],
        *,
        model_id: str = "fake/model",
    ) -> None:
        self._steps = list(steps)
        self.model_id = model_id
        self.calls = 0
        self.captured_options: list[GenerationOptions | None] = []
        self.captured_messages: list[Sequence[ChatMessage]] = []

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
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[ModelStreamChunk]:
        _ = json_schema
        self.captured_messages.append(list(messages))
        self.captured_options.append(options)
        step = self._steps[min(self.calls, len(self._steps) - 1)]
        self.calls += 1
        async for chunk in step(options):
            yield chunk


def _good_json_payload(answer: str = "Cloud margin was 31.4%.") -> str:
    return json.dumps(
        {
            "answer": answer,
            "citations": [{"doc_id": "10k_2024", "page_number": 12, "quote": "Cloud | 31.4%"}],
            "confidence_note": None,
        }
    )


def _ok_step(
    answer: str = "Cloud margin was 31.4%.",
    *,
    delay_before_first: float = 0.0,
) -> Callable[[GenerationOptions | None], AsyncIterator[ModelStreamChunk]]:
    payload = _good_json_payload(answer)

    async def _run(options: GenerationOptions | None) -> AsyncIterator[ModelStreamChunk]:
        _ = options
        if delay_before_first > 0.0:
            await asyncio.sleep(delay_before_first)
        yield ModelTextDelta(delta=payload)
        yield ModelCompletionDone(raw_json=payload, input_tokens=50, output_tokens=20)

    return _run


def _error_step(
    kind: ProviderErrorKind,
    *,
    retryable: bool = True,
) -> Callable[[GenerationOptions | None], AsyncIterator[ModelStreamChunk]]:
    async def _run(options: GenerationOptions | None) -> AsyncIterator[ModelStreamChunk]:
        _ = options
        if False:
            yield ModelTextDelta(delta="")
        raise ProviderError(f"simulated {kind}", kind=kind, retryable=retryable)

    return _run


def _stall_chunk_step(
    stall_seconds: float,
) -> Callable[[GenerationOptions | None], AsyncIterator[ModelStreamChunk]]:
    async def _run(options: GenerationOptions | None) -> AsyncIterator[ModelStreamChunk]:
        _ = options
        yield ModelTextDelta(delta='{"answer": "Cloud')
        await asyncio.sleep(stall_seconds)
        yield ModelCompletionDone(raw_json=_good_json_payload(), input_tokens=10, output_tokens=5)

    return _run


class TestQueryEngineFaultTolerance:
    async def test_runaway_whitespace_retries_with_perturbed_options_and_succeeds(self) -> None:
        provider = _ScriptedStreamProvider(
            [
                _error_step(ProviderErrorKind.RUNAWAY_WHITESPACE, retryable=True),
                _ok_step("Cloud margin was 31.4%."),
            ],
            model_id="primary/model",
        )
        policy = GenerationPolicy(
            hedge_delay_seconds=None,
            retry_backoff_base_seconds=0.0,
            retry_backoff_max_seconds=0.0,
            retry_temperature=0.2,
            retry_frequency_penalty=0.2,
        )
        engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            provider,
            generation_policy=policy,
        )

        outcome = await engine.ask(QueryRequest(query="What was Cloud margin?")).collect()

        assert isinstance(outcome, AnsweredOutcome)
        assert outcome.attempts_used == 2
        assert provider.captured_options[0] == GenerationOptions(temperature=0.0, frequency_penalty=0.0)
        assert provider.captured_options[1] == GenerationOptions(temperature=0.2, frequency_penalty=0.2)

    async def test_transient_provider_errors_do_not_burn_healing_retries_and_fallback_works(self) -> None:
        bad_citation_json = json.dumps(
            {
                "answer": "Cloud margin was 31.4%.",
                "citations": [{"doc_id": "10k_2024", "page_number": 99, "quote": "31.4%"}],
                "confidence_note": None,
            }
        )

        async def _bad_citation_step(options: GenerationOptions | None) -> AsyncIterator[ModelStreamChunk]:
            _ = options
            yield ModelTextDelta(delta=bad_citation_json)
            yield ModelCompletionDone(raw_json=bad_citation_json, input_tokens=20, output_tokens=10)

        primary = _ScriptedStreamProvider(
            [
                _error_step(ProviderErrorKind.RATE_LIMITED, retryable=True),
                _error_step(ProviderErrorKind.RATE_LIMITED, retryable=True),
                _error_step(ProviderErrorKind.RATE_LIMITED, retryable=True),
            ],
            model_id="primary/model",
        )
        fallback = _ScriptedStreamProvider(
            [
                _bad_citation_step,
                _ok_step("Cloud margin was 31.4%."),
            ],
            model_id="fallback/model",
        )
        policy = GenerationPolicy(
            hedge_delay_seconds=None,
            max_transport_retries=1,
            retry_backoff_base_seconds=0.0,
            retry_backoff_max_seconds=0.0,
        )
        engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            primary,
            fallback_providers=[fallback],
            generation_policy=policy,
        )

        outcome = await engine.ask(QueryRequest(query="What was Cloud margin?")).collect()
        assert isinstance(outcome, AnsweredOutcome)
        assert outcome.model_used == "fallback/model"
        assert fallback.calls == 2

        exhausted_primary = _ScriptedStreamProvider(
            [_error_step(ProviderErrorKind.SERVER_ERROR, retryable=True)],
            model_id="primary/model",
        )
        exhausted_fallback = _ScriptedStreamProvider(
            [_error_step(ProviderErrorKind.SERVER_ERROR, retryable=True)],
            model_id="fallback/model",
        )
        exhausted_engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            exhausted_primary,
            fallback_providers=[exhausted_fallback],
            generation_policy=policy,
        )
        failed = await exhausted_engine.ask(QueryRequest(query="What was Cloud margin?")).collect()
        assert isinstance(failed, FailedOutcome)
        assert failed.failure_kind == FailureKind.PROVIDER_EXHAUSTED

    async def test_ttft_and_chunk_timeout_triggers_fallback_or_deadline_exceeded(self) -> None:
        stalled_primary = _ScriptedStreamProvider(
            [_ok_step(delay_before_first=0.2)],
            model_id="primary/model",
        )
        fast_fallback = _ScriptedStreamProvider(
            [_ok_step("Recovered from TTFT timeout.")],
            model_id="fallback/model",
        )
        policy = GenerationPolicy(
            ttft_timeout_seconds=0.03,
            chunk_timeout_seconds=0.03,
            attempt_timeout_seconds=0.5,
            total_deadline_seconds=1.0,
            hedge_delay_seconds=None,
            max_transport_retries=1,
            retry_backoff_base_seconds=0.0,
            retry_backoff_max_seconds=0.0,
        )
        engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            stalled_primary,
            fallback_providers=[fast_fallback],
            generation_policy=policy,
        )
        outcome = await engine.ask(QueryRequest(query="What was Cloud margin?")).collect()
        assert isinstance(outcome, AnsweredOutcome)
        assert outcome.model_used == "fallback/model"

        chunk_stall_primary = _ScriptedStreamProvider(
            [_stall_chunk_step(stall_seconds=0.2)],
            model_id="primary/model",
        )
        deadline_policy = GenerationPolicy(
            ttft_timeout_seconds=0.05,
            chunk_timeout_seconds=0.03,
            attempt_timeout_seconds=0.2,
            total_deadline_seconds=0.06,
            hedge_delay_seconds=None,
            max_transport_retries=1,
            retry_backoff_base_seconds=0.0,
            retry_backoff_max_seconds=0.0,
        )
        deadline_engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            chunk_stall_primary,
            generation_policy=deadline_policy,
        )
        failed = await deadline_engine.ask(QueryRequest(query="What was Cloud margin?")).collect()
        assert isinstance(failed, FailedOutcome)
        assert failed.failure_kind == FailureKind.DEADLINE_EXCEEDED

    async def test_hedged_race_wins_on_secondary_when_primary_stalls(self) -> None:
        slow_primary = _ScriptedStreamProvider(
            [_ok_step("Slow primary", delay_before_first=0.25)],
            model_id="primary/slow",
        )
        fast_secondary = _ScriptedStreamProvider(
            [_ok_step("Fast secondary", delay_before_first=0.005)],
            model_id="secondary/fast",
        )
        policy = GenerationPolicy(
            hedge_delay_seconds=0.02,
            ttft_timeout_seconds=1.0,
            chunk_timeout_seconds=1.0,
            attempt_timeout_seconds=2.0,
            total_deadline_seconds=3.0,
        )
        engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            slow_primary,
            fallback_providers=[fast_secondary],
            generation_policy=policy,
        )

        outcome = await engine.ask(QueryRequest(query="What was Cloud margin?")).collect()
        assert isinstance(outcome, AnsweredOutcome)
        assert outcome.hedged is True
        assert outcome.model_used == "secondary/fast"
        assert outcome.answer.answer == "Fast secondary"

    async def test_reasoning_heartbeats_prevent_ttft_timeout(self) -> None:
        payload = _good_json_payload("Heartbeat kept stream alive.")

        async def _heartbeat_step(options: GenerationOptions | None) -> AsyncIterator[ModelStreamChunk]:
            _ = options
            for _ in range(4):
                await asyncio.sleep(0.02)
                yield ModelTextDelta(delta="")
            yield ModelTextDelta(delta=payload)
            yield ModelCompletionDone(raw_json=payload, input_tokens=10, output_tokens=5)

        provider = _ScriptedStreamProvider([_heartbeat_step], model_id="primary/reasoning")
        policy = GenerationPolicy(
            ttft_timeout_seconds=0.04,
            chunk_timeout_seconds=0.1,
            attempt_timeout_seconds=0.5,
            total_deadline_seconds=1.0,
            hedge_delay_seconds=None,
        )
        engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            provider,
            generation_policy=policy,
        )

        outcome = await engine.ask(QueryRequest(query="What was Cloud margin?")).collect()
        assert isinstance(outcome, AnsweredOutcome)
        assert outcome.attempts_used == 1
        assert outcome.answer.answer == "Heartbeat kept stream alive."

    async def test_failure_kinds_truncation_runaway_validation_and_retrieval_error(self) -> None:
        policy = GenerationPolicy(
            hedge_delay_seconds=None,
            max_transport_retries=1,
            retry_backoff_base_seconds=0.0,
            retry_backoff_max_seconds=0.0,
        )

        async def _truncated_step(options: GenerationOptions | None) -> AsyncIterator[ModelStreamChunk]:
            _ = options
            yield ModelTextDelta(delta='{"answer": "partial')
            yield ModelCompletionDone(
                raw_json='{"answer": "partial',
                input_tokens=10,
                output_tokens=5,
                finish_reason=FinishReason.LENGTH,
            )

        truncation_corpus = _StubCorpus(_evidence())
        truncation_engine = QueryEngine(
            cast(Corpus, truncation_corpus),
            _ScriptedStreamProvider([_truncated_step], model_id="primary/trunc"),
            generation_policy=policy,
        )
        trunc_outcome = await truncation_engine.ask(QueryRequest(query="q")).collect()
        assert isinstance(trunc_outcome, FailedOutcome)
        assert trunc_outcome.failure_kind == FailureKind.TRUNCATION_EXHAUSTED
        assert trunc_outcome.attempts_used == 1 + truncation_corpus.profile.max_healing_retries

        runaway_engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            _ScriptedStreamProvider(
                [_error_step(ProviderErrorKind.RUNAWAY_WHITESPACE, retryable=True)],
                model_id="primary/runaway",
            ),
            generation_policy=policy,
        )
        runaway_outcome = await runaway_engine.ask(QueryRequest(query="q")).collect()
        assert isinstance(runaway_outcome, FailedOutcome)
        assert runaway_outcome.failure_kind == FailureKind.RUNAWAY_GENERATION

        bad_json = json.dumps(
            {
                "answer": "Invalid page",
                "citations": [{"doc_id": "10k_2024", "page_number": 99, "quote": "31.4%"}],
                "confidence_note": None,
            }
        )

        async def _invalid_step(options: GenerationOptions | None) -> AsyncIterator[ModelStreamChunk]:
            _ = options
            yield ModelTextDelta(delta=bad_json)
            yield ModelCompletionDone(raw_json=bad_json, input_tokens=10, output_tokens=5)

        validation_engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            _ScriptedStreamProvider([_invalid_step], model_id="primary/invalid"),
            generation_policy=policy,
        )
        val_outcome = await validation_engine.ask(QueryRequest(query="q")).collect()
        assert isinstance(val_outcome, FailedOutcome)
        assert val_outcome.failure_kind == FailureKind.VALIDATION_EXHAUSTED

        class _ExplodingCorpus:
            profile = PROFILES[ProfileName.V3_HARDENED]

            async def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalDecision:
                _ = (args, kwargs)
                raise RuntimeError("pgvector down")

        retrieval_engine = QueryEngine(
            cast(Corpus, _ExplodingCorpus()),
            _ScriptedStreamProvider([_ok_step()], model_id="primary/unused"),
        )
        ret_outcome = await retrieval_engine.ask(QueryRequest(query="q")).collect()
        assert isinstance(ret_outcome, FailedOutcome)
        assert ret_outcome.failure_kind == FailureKind.RETRIEVAL_ERROR
        assert ret_outcome.attempts_used == 0

    async def test_half_open_secondary_probe_released_when_primary_wins_hedged_race(self) -> None:
        now = [0.0]
        primary = _ScriptedStreamProvider(
            [_ok_step("Primary won", delay_before_first=0.04)],
            model_id="primary/model",
        )
        secondary = _ScriptedStreamProvider(
            [_ok_step("Secondary slow", delay_before_first=0.2)],
            model_id="secondary/model",
        )
        policy = GenerationPolicy(
            circuit_failure_threshold=1,
            circuit_cooldown_seconds=1.0,
            hedge_delay_seconds=0.01,
            ttft_timeout_seconds=1.0,
            chunk_timeout_seconds=1.0,
            attempt_timeout_seconds=2.0,
            total_deadline_seconds=3.0,
        )
        engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            primary,
            fallback_providers=[secondary],
            generation_policy=policy,
            clock=lambda: now[0],
        )

        # Trip secondary (slot 1) to OPEN, then advance clock past cooldown so it becomes HALF_OPEN.
        engine._circuit_registry.record_transport_failure(1)
        assert engine._circuit_registry.state(1) == CircuitState.OPEN
        now[0] = 2.0
        assert engine._circuit_registry.state(1) == CircuitState.HALF_OPEN

        outcome = await engine.ask(QueryRequest(query="What was Cloud margin?")).collect()
        assert isinstance(outcome, AnsweredOutcome)
        assert outcome.model_used == "primary/model"
        assert outcome.hedged is True
        assert secondary.calls == 1
        assert engine._circuit_registry.state(1) == CircuitState.HALF_OPEN
        assert engine._circuit_registry.claim_if_half_open(1) is True

    async def test_no_spurious_retry_reset_when_backoff_exceeds_remaining_deadline(self) -> None:
        now = [0.0]
        policy = GenerationPolicy(
            total_deadline_seconds=0.1,
            hedge_delay_seconds=None,
            max_transport_retries=2,
            retry_backoff_base_seconds=0.5,
            retry_backoff_max_seconds=2.0,
        )
        engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            _ScriptedStreamProvider(
                [_error_step(ProviderErrorKind.RATE_LIMITED, retryable=True)],
                model_id="primary/model",
            ),
            generation_policy=policy,
            clock=lambda: now[0],
        )

        events = [event async for event in engine.ask(QueryRequest(query="q"))]
        assert not any(isinstance(event, RetryResetEvent) for event in events)
        terminal = events[-1]
        assert isinstance(terminal, FailedOutcome)
        assert terminal.failure_kind == FailureKind.DEADLINE_EXCEEDED

    async def test_healing_messages_preserved_across_transport_retry(self) -> None:
        bad_json = json.dumps(
            {
                "answer": "Invalid page",
                "citations": [{"doc_id": "10k_2024", "page_number": 99, "quote": "31.4%"}],
                "confidence_note": None,
            }
        )

        async def _invalid_step(options: GenerationOptions | None) -> AsyncIterator[ModelStreamChunk]:
            _ = options
            yield ModelTextDelta(delta=bad_json)
            yield ModelCompletionDone(raw_json=bad_json, input_tokens=10, output_tokens=5)

        provider = _ScriptedStreamProvider(
            [
                _invalid_step,
                _error_step(ProviderErrorKind.RATE_LIMITED, retryable=True),
                _ok_step("Cloud margin was 31.4%."),
            ],
            model_id="primary/model",
        )
        policy = GenerationPolicy(
            hedge_delay_seconds=None,
            max_transport_retries=1,
            retry_backoff_base_seconds=0.0,
            retry_backoff_max_seconds=0.0,
        )
        engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            provider,
            generation_policy=policy,
        )

        outcome = await engine.ask(QueryRequest(query="What was Cloud margin?")).collect()
        assert isinstance(outcome, AnsweredOutcome)
        assert outcome.attempts_used == 3
        assert len(provider.captured_messages[1]) > len(provider.captured_messages[0])
        assert provider.captured_messages[2] == provider.captured_messages[1]


class TestProviderCircuitRegistry:
    async def test_circuit_trips_open_skips_primary_probes_half_open_and_ignores_validation_errors(self) -> None:
        now = 100.0

        def _clock() -> float:
            return now

        registry = ProviderCircuitRegistry(
            2,
            failure_threshold=2,
            cooldown_seconds=10.0,
            clock=_clock,
        )
        assert registry.state(0) == CircuitState.CLOSED
        registry.record_transport_failure(0)
        assert registry.state(0) == CircuitState.CLOSED
        registry.record_transport_failure(0)
        assert registry.state(0) == CircuitState.OPEN
        assert registry.candidate_slots() == [1]

        now += 10.0
        assert registry.state(0) == CircuitState.HALF_OPEN
        assert registry.candidate_slots() == [0, 1]
        assert registry.claim_if_half_open(0) is True
        assert registry.claim_if_half_open(0) is False
        registry.record_success(0)
        assert registry.state(0) == CircuitState.CLOSED

        bad_citation_json = json.dumps(
            {
                "answer": "Cloud margin was 31.4%.",
                "citations": [{"doc_id": "10k_2024", "page_number": 99, "quote": "31.4%"}],
                "confidence_note": None,
            }
        )

        async def _bad_citation_step(options: GenerationOptions | None) -> AsyncIterator[ModelStreamChunk]:
            _ = options
            yield ModelTextDelta(delta=bad_citation_json)
            yield ModelCompletionDone(raw_json=bad_citation_json, input_tokens=20, output_tokens=10)

        primary = _ScriptedStreamProvider(
            [_bad_citation_step, _ok_step("Healed after validation error.")],
            model_id="primary/model",
        )
        engine_registry = ProviderCircuitRegistry(
            1,
            failure_threshold=1,
            cooldown_seconds=30.0,
            clock=_clock,
        )
        engine = QueryEngine(
            cast(Corpus, _StubCorpus(_evidence())),
            primary,
            generation_policy=GenerationPolicy(hedge_delay_seconds=None, circuit_failure_threshold=1),
            circuit_registry=engine_registry,
            clock=_clock,
        )
        outcome = await engine.ask(QueryRequest(query="What was Cloud margin?")).collect()
        assert isinstance(outcome, AnsweredOutcome)
        assert engine_registry.state(0) == CircuitState.CLOSED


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

    def test_extract_credential_candidate_parses_urls_and_passwords(self) -> None:
        assert extract_credential_candidate("  my-secret-pass  ") == ("my-secret-pass", False)
        assert extract_credential_candidate(
            "  https://demo.example.com/chat?foo=1&token=tok-123&bar=2  "
        ) == ("tok-123", True)
        assert extract_credential_candidate("/?token=tok-456") == ("tok-456", True)
        assert extract_credential_candidate("   ") == ("", False)

    def test_access_policy_rejects_short_access_password(self) -> None:
        with pytest.raises(ValueError, match="access_password must be at least 8 characters"):
            AccessPolicy(
                magic_token="test-magic-token-0000",
                hmac_secret="a" * 32,
                access_password="short",
            )

    def test_login_credential_exchange_fallback_separate_password_and_throttling(self) -> None:
        current = [datetime(2026, 12, 12, 12, 0, tzinfo=UTC)]
        fallback_gate = AccessGate(
            AccessPolicy(
                magic_token="test-magic-token-0000",
                hmac_secret="a" * 32,
            ),
            clock=lambda: current[0],
        )
        assert isinstance(
            fallback_gate.exchange_login_credential("test-magic-token-0000", client_key="1.2.3.4"),
            SessionGrant,
        )

        separate_gate = AccessGate(
            AccessPolicy(
                magic_token="test-magic-token-0000",
                hmac_secret="a" * 32,
                access_password="shared-pass-99",
                login_max_failures=2,
                login_failure_window_seconds=60,
            ),
            clock=lambda: current[0],
        )
        assert isinstance(
            separate_gate.exchange_login_credential("shared-pass-99", client_key="10.0.0.1"),
            SessionGrant,
        )
        assert isinstance(
            separate_gate.exchange_login_credential(
                "https://demo.example.com/chat?token=test-magic-token-0000",
                client_key="10.0.0.1",
            ),
            SessionGrant,
        )
        assert isinstance(
            separate_gate.exchange_login_credential(
                "https://demo.example.com/chat?token=shared-pass-99",
                client_key="10.0.0.2",
            ),
            AuthRejected,
        )

        # Clear failure counter after a valid login
        assert isinstance(
            separate_gate.exchange_login_credential("shared-pass-99", client_key="10.0.0.2"),
            SessionGrant,
        )
        assert isinstance(
            separate_gate.exchange_login_credential("wrong-pass", client_key="10.0.0.2"),
            AuthRejected,
        )
        assert isinstance(
            separate_gate.exchange_login_credential("wrong-pass-2", client_key="10.0.0.2"),
            AuthRejected,
        )

        throttled = separate_gate.exchange_login_credential("shared-pass-99", client_key="10.0.0.2")
        assert isinstance(throttled, AuthThrottled)
        assert throttled.retry_after_seconds == 60

        current[0] = current[0] + timedelta(seconds=61)
        recovered = separate_gate.exchange_login_credential("shared-pass-99", client_key="10.0.0.2")
        assert isinstance(recovered, SessionGrant)


class _FakeDbCursor:
    def __init__(
        self,
        rows: list[tuple[Any, ...]],
        captured_params: list[tuple[Any, ...]],
        *,
        adjacent_rows: list[tuple[Any, ...]] | None = None,
        adjacent_error: Exception | None = None,
        captured_sql: list[str] | None = None,
    ) -> None:
        self._rows = rows
        self._adjacent_rows = adjacent_rows
        self._adjacent_error = adjacent_error
        self._captured_params = captured_params
        self._captured_sql = captured_sql
        self._last_is_adjacent = False

    async def __aenter__(self) -> _FakeDbCursor:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        self._captured_params.append(params)
        if self._captured_sql is not None:
            self._captured_sql.append(sql)
        self._last_is_adjacent = "page_number = ANY" in sql
        if self._last_is_adjacent and self._adjacent_error is not None:
            raise self._adjacent_error

    async def fetchall(self) -> list[tuple[Any, ...]]:
        if self._last_is_adjacent and self._adjacent_rows is not None:
            return list(self._adjacent_rows)
        return list(self._rows)


class _FakeDbConnection:
    def __init__(
        self,
        rows: list[tuple[Any, ...]],
        captured_params: list[tuple[Any, ...]],
        *,
        adjacent_rows: list[tuple[Any, ...]] | None = None,
        adjacent_error: Exception | None = None,
        captured_sql: list[str] | None = None,
    ) -> None:
        self._rows = rows
        self._adjacent_rows = adjacent_rows
        self._adjacent_error = adjacent_error
        self._captured_params = captured_params
        self._captured_sql = captured_sql

    def cursor(self) -> _FakeDbCursor:
        return _FakeDbCursor(
            self._rows,
            self._captured_params,
            adjacent_rows=self._adjacent_rows,
            adjacent_error=self._adjacent_error,
            captured_sql=self._captured_sql,
        )


class _FakeDbPool:
    def __init__(
        self,
        rows: list[tuple[Any, ...]],
        *,
        adjacent_rows: list[tuple[Any, ...]] | None = None,
        adjacent_error: Exception | None = None,
    ) -> None:
        self._rows = rows
        self._adjacent_rows = adjacent_rows
        self._adjacent_error = adjacent_error
        self.captured_params: list[tuple[Any, ...]] = []
        self.captured_sql: list[str] = []

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_FakeDbConnection]:
        yield _FakeDbConnection(
            self._rows,
            self.captured_params,
            adjacent_rows=self._adjacent_rows,
            adjacent_error=self._adjacent_error,
            captured_sql=self.captured_sql,
        )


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
            profile=replace(
                PROFILES[ProfileName.V3_HARDENED],
                enable_adjacent_page_expansion=False,
            ),
            reranker=reranker,
        )

        decision = await corpus.retrieve("What was Cloud margin?", top_k=2)

        assert isinstance(decision, GroundedEvidence)
        # top_k=2 -> candidate_k=24 -> sql_limit=48
        assert pool.captured_sql[0] == "SET LOCAL hnsw.iterative_scan = relaxed_order"
        assert pool.captured_params[1][-1] == 48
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
        assert pool.captured_sql[0] == "SET LOCAL hnsw.iterative_scan = relaxed_order"
        assert pool.captured_params[1][-1] == 2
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
            profile=replace(
                PROFILES[ProfileName.V3_HARDENED],
                enable_adjacent_page_expansion=False,
            ),
            reranker=reranker,
        )

        decision = await corpus.retrieve("What was Cloud margin?", top_k=2)

        assert isinstance(decision, GroundedEvidence)
        assert len(reranker.calls) == 1
        assert [c.content for c in decision.chunks] == ["chunk-0", "chunk-1"]
        assert all(c.rerank_score is None for c in decision.chunks)

    async def test_post_rerank_refusal_short_circuits_before_adjacent_pages_vlm_and_llm(
        self,
    ) -> None:
        rows = [
            _sql_row(
                doc_id="10k",
                page=5,
                content=f"{VISUAL_CONTENT_HEADING}\n\nRevenue chart",
                dense=0.62,
                bm25=0.35,
                rrf=0.031,
            ),
            _sql_row(doc_id="10k", page=6, content="Adjacent text", dense=0.58, bm25=0.20, rrf=0.028),
        ]
        pool = _FakeDbPool(
            rows,
            adjacent_rows=[_adjacent_sql_row(doc_id="10k", page=4, content="p4-should-not-load")],
        )
        reranker = _FakeReranker(
            [
                RerankResult(index=0, relevance_score=0.03),
                RerankResult(index=1, relevance_score=0.01),
            ]
        )
        provider = _FakeProvider([])
        store = _FakePageImageStore({("10k", 5): b"png-10k-5"})
        reader = _FakeQueryVisualReader()
        corpus = Corpus(
            pool,
            provider,
            profile=PROFILES[ProfileName.V3_HARDENED],
            reranker=reranker,
        )
        engine = QueryEngine(
            corpus,
            provider,
            visual_reader=reader,
            page_image_store=store,
        )

        outcome = await engine.ask(
            QueryRequest(query="What is the FDA approval pathway for biologics?", top_k=2)
        ).collect()

        assert isinstance(outcome, RefusedOutcome)
        assert outcome.reason == RefusalReason.LOW_RERANK_SCORE
        assert "0.0300" in outcome.refusal_message
        assert "0.15" in outcome.refusal_message
        assert provider.stream_calls == 0
        assert len(pool.captured_sql) == 2
        assert pool.captured_sql[0] == "SET LOCAL hnsw.iterative_scan = relaxed_order"
        assert reader.calls == []
        assert store.requested == []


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

    async def test_inspect_visual_pages_respects_budget_and_fails_open_on_timeout(self) -> None:
        class _SlowVisualReader:
            @property
            def model_id(self) -> str:
                return "slow/vlm"

            async def read_visual_pages(
                self,
                *,
                query: str,
                pages: Sequence[tuple[str, int, bytes]],
            ) -> str:
                _ = (query, pages)
                await asyncio.sleep(0.2)
                return "Should time out before returning"

        evidence = _evidence()
        store = _FakePageImageStore({("10k_2024", 12): b"png-12"})
        provider = _FakeProvider([_good_json_payload("Text fallback succeeded.")])
        engine = QueryEngine(
            cast(Corpus, _StubCorpus(evidence, ProfileName.V3_HARDENED)),
            provider,
            visual_reader=_SlowVisualReader(),
            page_image_store=store,
            generation_policy=GenerationPolicy(
                visual_inspection_budget_seconds=0.02,
                hedge_delay_seconds=None,
            ),
        )

        visual_text = await engine._inspect_visual_pages(evidence, deadline=engine._clock() + 10.0)
        assert visual_text == ""

        outcome = await engine.ask(QueryRequest(query="What was Cloud margin?")).collect()
        assert isinstance(outcome, AnsweredOutcome)
        assert outcome.answer.answer == "Text fallback succeeded."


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

    def test_resolves_nested_domain_subdirs_and_rejects_escaping_symlinks(
        self,
        tmp_path: pathlib.Path,
    ) -> None:
        pdf_dir = tmp_path / "pdfs"
        (pdf_dir / "finance").mkdir(parents=True)
        (pdf_dir / "legal").mkdir(parents=True)

        def _make_pdf(target: pathlib.Path, label: str) -> None:
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((72, 72), label)
            doc.save(target)
            doc.close()

        _make_pdf(pdf_dir / "flat_doc.pdf", "Flat")
        _make_pdf(pdf_dir / "finance" / "fin_nested.pdf", "Finance Nested")
        _make_pdf(pdf_dir / "legal" / "legal_nested.pdf", "Legal Nested")

        outside = tmp_path / "outside_secret.pdf"
        _make_pdf(outside, "Secret")
        (pdf_dir / "legal" / "escape_link.pdf").symlink_to(outside)

        store = DirectoryPdfPageImageStore(pdf_dir, dpi=72)
        for doc_id in ("flat_doc", "fin_nested", "legal_nested"):
            png = store.load_page_png(doc_id, 1)
            assert png is not None
            assert png.startswith(b"\x89PNG\r\n\x1a\n")

        assert store.load_page_png("escape_link", 1) is None
        assert store.load_page_png("legal/legal_nested", 1) is None
        assert store.load_page_png("../outside_secret", 1) is None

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


def _scored_chunk(
    doc_id: str,
    page_number: int,
    content: str = "chunk",
    *,
    rrf: float = 0.03,
) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=ChunkId(uuid4()),
        doc_id=DocId(doc_id),
        page_number=page_number,
        domain=DomainId("finance"),
        has_table=False,
        content=content,
        dense_similarity=0.80,
        bm25_score=0.40,
        rrf_score=rrf,
    )


def _adjacent_sql_row(
    *,
    doc_id: str,
    page: int,
    content: str,
    has_table: bool = False,
) -> tuple[Any, ...]:
    return (uuid4(), doc_id, page, "finance", has_table, content)


class TestAdjacentPageExpansion:
    def test_select_adjacent_page_targets_dominance_ties_bounds_and_dedup(self) -> None:
        assert select_adjacent_page_targets(()) is None

        # Dominant doc has more chunks even if another doc appears first
        chunks_majority = (
            _scored_chunk("other_doc", 10),
            _scored_chunk("main_doc", 5),
            _scored_chunk("main_doc", 3),
        )
        assert select_adjacent_page_targets(chunks_majority) == (DocId("main_doc"), (4, 6, 2))

        # Tie breaks by earliest appearance in ranked chunks
        chunks_tie = (
            _scored_chunk("first_doc", 1),
            _scored_chunk("second_doc", 4),
            _scored_chunk("second_doc", 5),
            _scored_chunk("first_doc", 2),
        )
        assert select_adjacent_page_targets(chunks_tie) == (DocId("first_doc"), (3,))

        # Lower bound excludes page 0 and excludes pages already present
        chunks_page_one = (_scored_chunk("solo", 1),)
        assert select_adjacent_page_targets(chunks_page_one) == (DocId("solo"), (2,))

    async def test_v3_hardened_expands_from_pool_and_db_respects_cap_and_preserves_gate_scores(
        self,
    ) -> None:
        rows = [
            _sql_row(doc_id="10k", page=5, content="p5-main", dense=0.84, bm25=0.50, rrf=0.033),
            _sql_row(doc_id="10k", page=8, content="p8-main", dense=0.72, bm25=0.35, rrf=0.030),
            _sql_row(doc_id="10k", page=4, content="p4-pool-low", dense=0.60, bm25=0.20, rrf=0.021),
            _sql_row(doc_id="10k", page=4, content="p4-pool-high", dense=0.61, bm25=0.21, rrf=0.028),
            _sql_row(doc_id="other", page=6, content="other-p6", dense=0.59, bm25=0.10, rrf=0.024),
        ]
        # Reranker picks p5-main (idx 0) then p8-main (idx 1) -> adjacent targets: (4, 6, 7, 9).
        # Page 4 is covered by candidate_pool (2 chunks); pages 6, 7, 9 fetched via batched SQL.
        adjacent_rows = [
            _adjacent_sql_row(doc_id="10k", page=6, content="p6-db-a"),
            _adjacent_sql_row(doc_id="10k", page=7, content="p7-db-a"),
            _adjacent_sql_row(doc_id="10k", page=9, content="p9-db-a"),
        ]
        pool = _FakeDbPool(rows, adjacent_rows=adjacent_rows)
        reranker = _FakeReranker(
            [
                RerankResult(index=0, relevance_score=0.96),
                RerankResult(index=1, relevance_score=0.88),
            ]
        )
        thresholds = RelevanceThresholds()
        profile = replace(PROFILES[ProfileName.V3_HARDENED], max_adjacent_chunks=3)
        corpus = Corpus(
            pool,
            _FakeProvider([]),
            thresholds=thresholds,
            profile=profile,
            reranker=reranker,
        )

        decision = await corpus.retrieve("Multi-page revenue breakdown", top_k=2)

        assert isinstance(decision, GroundedEvidence)
        assert [c.content for c in decision.chunks] == [
            "p5-main",
            "p8-main",
            "p4-pool-high",
            "p4-pool-low",
            "p6-db-a",
        ]
        assert decision.chunks[0].rerank_score == 0.96
        assert decision.chunks[1].rerank_score == 0.88
        assert decision.chunks[4].dense_similarity == 0.0
        assert decision.chunks[4].bm25_score == 0.0
        assert decision.chunks[4].rrf_score == 0.0
        assert pool.captured_sql[0] == "SET LOCAL hnsw.iterative_scan = relaxed_order"
        assert len(pool.captured_sql) == 3
        assert pool.captured_params[2] == (
            "v3_hardened",
            "10k",
            [6, 7, 9],
            None,
            None,
            None,
            None,
        )
        assert decision.max_dense_similarity == 0.84
        assert decision.max_bm25_score == 0.50
        assert decision.top_rrf_score == 0.033
        assert decision.thresholds == thresholds
        assert decision.gate_bypassed is False

    async def test_adjacent_page_expansion_enforces_search_filters(self) -> None:
        rows = [_sql_row(doc_id="10k", page=5, content="p5-table", dense=0.84, bm25=0.50, rrf=0.033)]
        pool = _FakeDbPool(rows, adjacent_rows=[_adjacent_sql_row(doc_id="10k", page=6, content="p6-table")])
        corpus = Corpus(
            pool,
            _FakeProvider([]),
            thresholds=RelevanceThresholds(),
            profile=PROFILES[ProfileName.V3_HARDENED],
        )
        decision = await corpus.retrieve(
            "Revenue table",
            filters=SearchFilter(domain=DomainId("finance"), has_table=True),
            top_k=2,
        )
        assert isinstance(decision, GroundedEvidence)
        assert pool.captured_sql[0] == "SET LOCAL hnsw.iterative_scan = relaxed_order"
        assert pool.captured_params[2] == (
            "v3_hardened",
            "10k",
            [4, 6],
            "finance",
            "finance",
            True,
            True,
        )

    async def test_never_expands_on_refused_or_v2_hybrid_table(self) -> None:
        ood_rows = [
            _sql_row(doc_id="10k", page=2, content="irrelevant", dense=0.11, bm25=0.0, rrf=0.015),
        ]
        ood_pool = _FakeDbPool(
            ood_rows,
            adjacent_rows=[_adjacent_sql_row(doc_id="10k", page=3, content="p3-should-not-load")],
        )
        ood_corpus = Corpus(
            ood_pool,
            _FakeProvider([]),
            profile=PROFILES[ProfileName.V3_HARDENED],
        )
        ood_decision = await ood_corpus.retrieve("Best pasta recipe?", top_k=2)
        assert isinstance(ood_decision, RefusedRetrieval)
        assert len(ood_pool.captured_sql) == 2
        assert ood_pool.captured_sql[0] == "SET LOCAL hnsw.iterative_scan = relaxed_order"

        v2_rows = [
            _sql_row(doc_id="10k", page=2, content="p2-main", dense=0.81, bm25=0.42, rrf=0.032),
        ]
        v2_pool = _FakeDbPool(
            v2_rows,
            adjacent_rows=[_adjacent_sql_row(doc_id="10k", page=3, content="p3-should-not-load")],
        )
        v2_corpus = Corpus(
            v2_pool,
            _FakeProvider([]),
            profile=PROFILES[ProfileName.V2_HYBRID_TABLE],
        )
        v2_decision = await v2_corpus.retrieve("Revenue margin?", top_k=2)
        assert isinstance(v2_decision, GroundedEvidence)
        assert [c.content for c in v2_decision.chunks] == ["p2-main"]
        assert len(v2_pool.captured_sql) == 2
        assert v2_pool.captured_sql[0] == "SET LOCAL hnsw.iterative_scan = relaxed_order"

    async def test_adjacent_sql_exception_fails_open_cleanly(self) -> None:
        rows = [
            _sql_row(doc_id="10k", page=3, content="p3-main", dense=0.82, bm25=0.45, rrf=0.032),
            _sql_row(doc_id="10k", page=2, content="p2-pool", dense=0.60, bm25=0.20, rrf=0.025),
        ]
        pool = _FakeDbPool(rows, adjacent_error=RuntimeError("db connection reset"))
        reranker = _FakeReranker([RerankResult(index=0, relevance_score=0.95)])
        corpus = Corpus(
            pool,
            _FakeProvider([]),
            profile=PROFILES[ProfileName.V3_HARDENED],
            reranker=reranker,
        )

        decision = await corpus.retrieve("Multi-page query", top_k=1)

        assert isinstance(decision, GroundedEvidence)
        assert [c.content for c in decision.chunks] == ["p3-main", "p2-pool"]
        assert len(pool.captured_sql) == 3
        assert pool.captured_sql[0] == "SET LOCAL hnsw.iterative_scan = relaxed_order"


class TestOpenAIProviderEmbedRetries:
    async def test_embed_retries_transient_429_and_503_respecting_retry_after(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = OpenAIModelProvider(
            api_key="sk-test",
            base_url="https://api.example.com/v1",
            llm_model="gpt-4o-mini",
            embedding_model="text-embedding-3-small",
            dimensions=3,
            embed_max_retries=4,
            embed_retry_base_seconds=0.5,
        )
        sibling = provider.with_model("gpt-4o")
        assert sibling._embed_max_retries == 4
        assert sibling._embed_retry_base_seconds == 0.5

        req = httpx.Request("POST", "https://api.example.com/v1/embeddings")
        resp_429 = httpx.Response(429, headers={"Retry-After": "1.25"}, request=req)
        resp_503 = httpx.Response(503, request=req)
        ok_resp = SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.1, 0.2, 0.3])])

        attempts = 0

        async def _fake_create(**kwargs: Any) -> Any:
            nonlocal attempts
            _ = kwargs
            attempts += 1
            if attempts == 1:
                raise RateLimitError("rate limited", response=cast(Any, resp_429), body=None)
            if attempts == 2:
                raise APIStatusError("service unavailable", response=cast(Any, resp_503), body=None)
            return ok_resp

        sleeps: list[float] = []

        async def _fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        monkeypatch.setattr(provider._embed_client.embeddings, "create", _fake_create)
        monkeypatch.setattr("hardened_doc_rag.providers.asyncio.sleep", _fake_sleep)

        vectors = await provider.embed(["quarterly revenue"], purpose="document")

        assert vectors == [(0.1, 0.2, 0.3)]
        assert attempts == 3
        assert sleeps == [1.25, 1.0]

    async def test_embed_fails_immediately_on_non_retryable_400(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = OpenAIModelProvider(
            api_key="sk-test",
            base_url="https://api.example.com/v1",
            llm_model="gpt-4o-mini",
            embedding_model="text-embedding-3-small",
            dimensions=3,
            embed_max_retries=4,
            embed_retry_base_seconds=0.5,
        )
        req = httpx.Request("POST", "https://api.example.com/v1/embeddings")
        resp_400 = httpx.Response(400, request=req)
        attempts = 0

        async def _fake_create(**kwargs: Any) -> Any:
            nonlocal attempts
            _ = kwargs
            attempts += 1
            raise APIStatusError("bad request", response=cast(Any, resp_400), body=None)

        sleeps: list[float] = []

        async def _fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        monkeypatch.setattr(provider._embed_client.embeddings, "create", _fake_create)
        monkeypatch.setattr("hardened_doc_rag.providers.asyncio.sleep", _fake_sleep)

        with pytest.raises(ProviderError) as exc_info:
            await provider.embed(["invalid input"], purpose="document")

        assert exc_info.value.kind == ProviderErrorKind.CLIENT_REJECTED
        assert exc_info.value.retryable is False
        assert attempts == 1
        assert sleeps == []

    async def test_embed_runs_batches_concurrently_and_preserves_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = OpenAIModelProvider(
            api_key="sk-test",
            base_url="https://api.example.com/v1",
            llm_model="gpt-4o-mini",
            embedding_model="text-embedding-3-small",
            dimensions=2,
            embed_batch_size=2,
            embed_concurrency=2,
        )
        sibling = provider.with_model("gpt-4o")
        assert sibling._embed_concurrency == 2
        assert sibling._embed_batch_size == 2

        in_flight = 0
        max_in_flight = 0
        batch0_started = asyncio.Event()
        batch1_done = asyncio.Event()

        async def _fake_create(**kwargs: Any) -> Any:
            nonlocal in_flight, max_in_flight
            batch: list[str] = kwargs["input"]
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                if batch[0] == "t0":
                    batch0_started.set()
                    await batch1_done.wait()
                elif batch[0] == "t2":
                    await batch0_started.wait()
                    batch1_done.set()
                else:
                    await asyncio.sleep(0)
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(index=idx, embedding=[float(text[1:]), float(idx)])
                        for idx, text in enumerate(batch)
                    ]
                )
            finally:
                in_flight -= 1

        monkeypatch.setattr(provider._embed_client.embeddings, "create", _fake_create)

        vectors = await provider.embed(["t0", "t1", "t2", "t3", "t4"], purpose="document")

        assert max_in_flight == 2
        assert vectors == [
            (0.0, 0.0),
            (1.0, 1.0),
            (2.0, 0.0),
            (3.0, 1.0),
            (4.0, 0.0),
        ]

    async def test_concurrent_embed_propagates_provider_error_directly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = OpenAIModelProvider(
            api_key="sk-test",
            base_url="https://api.example.com/v1",
            llm_model="gpt-4o-mini",
            embedding_model="text-embedding-3-small",
            dimensions=2,
            embed_batch_size=1,
            embed_concurrency=3,
            embed_max_retries=0,
        )
        req = httpx.Request("POST", "https://api.example.com/v1/embeddings")
        resp_400 = httpx.Response(400, request=req)

        async def _fake_create(**kwargs: Any) -> Any:
            batch: list[str] = kwargs["input"]
            if batch[0] == "bad":
                raise APIStatusError("bad request", response=cast(Any, resp_400), body=None)
            await asyncio.sleep(0)
            return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0, 2.0])])

        monkeypatch.setattr(provider._embed_client.embeddings, "create", _fake_create)

        with pytest.raises(ProviderError) as exc_info:
            await provider.embed(["ok1", "bad", "ok2"], purpose="document")

        assert exc_info.value.kind == ProviderErrorKind.CLIENT_REJECTED
        assert exc_info.value.retryable is False
