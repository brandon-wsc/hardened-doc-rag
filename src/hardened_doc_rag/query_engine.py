"""Deep QueryEngine module owning refusal short-circuiting, streaming JSON extraction, and self-healing.

Exposes one entry point `ask()` returning a `QueryStream` handle so streaming callers
(FastAPI SSE, Chainlit UI) and batch callers (Eval, CLI) share one execution path.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from time import monotonic, perf_counter

from pydantic import ValidationError

from hardened_doc_rag.corpus import Corpus
from hardened_doc_rag.types import (
    VISUAL_CONTENT_HEADING,
    AnswerDeltaEvent,
    AnsweredOutcome,
    ChatMessage,
    CitedAnswer,
    FailedOutcome,
    FailureKind,
    FinishReason,
    GenerationOptions,
    GenerationPolicy,
    GroundedEvidence,
    ModelCompletionDone,
    ModelProvider,
    ModelStreamChunk,
    ModelTextDelta,
    PageImageStore,
    ProviderError,
    ProviderErrorKind,
    QueryEvent,
    QueryOutcome,
    QueryRequest,
    QueryVisualReader,
    RefusalReason,
    RefusedOutcome,
    RefusedRetrieval,
    RetrievalCompletedEvent,
    RetrievalTrace,
    RetryResetEvent,
)

__all__ = [
    "CircuitState",
    "IncrementalJsonAnswerExtractor",
    "ProviderCircuitRegistry",
    "QueryEngine",
    "QueryStream",
]

_LOGGER = logging.getLogger(__name__)
_MAX_KEY_BUFFER_BYTES = 65_536
_JSON_WHITESPACE = " \t\r\n"
_KEY_BOUNDARY_PREFIXES = frozenset("{, \t\r\n")


class _ExtractorState(StrEnum):
    SEEKING_KEY = "seeking_key"
    SEEKING_COLON = "seeking_colon"
    SEEKING_OPEN_QUOTE = "seeking_open_quote"
    IN_STRING = "in_string"
    DONE = "done"
    ABORTED = "aborted"


class CircuitState(StrEnum):
    """Per-provider circuit breaker state."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(slots=True)
class _SlotCircuit:
    state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    opened_at: float | None = None
    probe_in_flight: bool = False


class ProviderCircuitRegistry:
    """Tracks per-slot circuit breaker state across primary and fallback ModelProviders."""

    def __init__(
        self,
        slot_count: int,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if slot_count < 1:
            raise ValueError("slot_count must be >= 1")
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if cooldown_seconds <= 0.0:
            raise ValueError("cooldown_seconds must be > 0")
        self._slot_count = slot_count
        self._failure_threshold = failure_threshold
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._slots = [_SlotCircuit() for _ in range(slot_count)]

    def _refresh_slot(self, slot_idx: int, now: float) -> _SlotCircuit:
        slot = self._slots[slot_idx]
        if (
            slot.state == CircuitState.OPEN
            and slot.opened_at is not None
            and (now - slot.opened_at) >= self._cooldown_seconds
        ):
            slot.state = CircuitState.HALF_OPEN
            slot.probe_in_flight = False
        return slot

    def state(self, slot_idx: int) -> CircuitState:
        """Return the current circuit state for `slot_idx` after cooldown evaluation."""
        return self._refresh_slot(slot_idx, self._clock()).state

    def candidate_slots(self, prefer_avoid_slot: int | None = None) -> list[int]:
        """Return healthy or probe-ready slot indices, failing open if all slots are OPEN."""
        now = self._clock()
        candidates: list[int] = []
        for idx in range(self._slot_count):
            slot = self._refresh_slot(idx, now)
            if slot.state == CircuitState.CLOSED or (
                slot.state == CircuitState.HALF_OPEN and not slot.probe_in_flight
            ):
                candidates.append(idx)

        if not candidates:
            candidates = list(range(self._slot_count))

        if prefer_avoid_slot is not None and prefer_avoid_slot in candidates and len(candidates) > 1:
            candidates = [idx for idx in candidates if idx != prefer_avoid_slot] + [prefer_avoid_slot]
        return candidates

    def claim_if_half_open(self, slot_idx: int) -> bool:
        """Reserve the single allowed probe when `slot_idx` is HALF_OPEN."""
        slot = self._refresh_slot(slot_idx, self._clock())
        if slot.state != CircuitState.HALF_OPEN:
            return True
        if slot.probe_in_flight:
            return False
        slot.probe_in_flight = True
        return True

    def release_probe(self, slot_idx: int) -> None:
        """Release an unfinished HALF_OPEN probe reservation (e.g., cancelled hedge loser)."""
        self._slots[slot_idx].probe_in_flight = False

    def record_success(self, slot_idx: int) -> None:
        """Reset `slot_idx` to CLOSED after a successful transport completion."""
        slot = self._slots[slot_idx]
        slot.state = CircuitState.CLOSED
        slot.consecutive_failures = 0
        slot.opened_at = None
        slot.probe_in_flight = False

    def record_transport_failure(self, slot_idx: int) -> None:
        """Record a transport or runaway failure and open the circuit when threshold is met."""
        slot = self._slots[slot_idx]
        slot.probe_in_flight = False
        if slot.state == CircuitState.HALF_OPEN:
            slot.state = CircuitState.OPEN
            slot.opened_at = self._clock()
            slot.consecutive_failures = self._failure_threshold
            return

        slot.consecutive_failures += 1
        if slot.consecutive_failures >= self._failure_threshold:
            slot.state = CircuitState.OPEN
            slot.opened_at = self._clock()


class QueryStream:
    """Single-use async stream with `.collect()` convenience for non-streaming callers."""

    def __init__(self, iterator_factory: Callable[[], AsyncIterator[QueryEvent]]) -> None:
        self._iterator_factory = iterator_factory
        self._consumed = False

    def __aiter__(self) -> AsyncIterator[QueryEvent]:
        if self._consumed:
            raise RuntimeError("QueryStream can only be iterated once")
        self._consumed = True
        return self._iterator_factory()

    async def collect(self) -> QueryOutcome:
        """Drain the stream and return its terminal QueryOutcome."""
        terminal: QueryOutcome | None = None
        async for event in self:
            if isinstance(event, (AnsweredOutcome, RefusedOutcome, FailedOutcome)):
                terminal = event
        if terminal is None:
            raise RuntimeError("QueryStream ended without a terminal outcome")
        return terminal


class IncrementalJsonAnswerExtractor:
    """State-machine extractor emitting `"answer"` string deltas from streamed JSON.

    Because CitedAnswer places `answer` first, streaming prose reaches the user
    immediately while citations finish streaming for final Pydantic validation.
    """

    def __init__(self) -> None:
        self._state = _ExtractorState.SEEKING_KEY
        self._buf = ""
        self._escape = False
        self._unicode_buf: str | None = None
        self._key_marker = '"answer"'

    def feed(self, json_delta: str) -> str:
        if self._state in (_ExtractorState.DONE, _ExtractorState.ABORTED) or not json_delta:
            return ""

        remaining = json_delta
        while remaining:
            if self._state == _ExtractorState.SEEKING_KEY:
                self._buf += remaining
                remaining = ""
                found = self._find_key_boundary()
                if found is None:
                    return ""
                remaining = found
                self._state = _ExtractorState.SEEKING_COLON
                continue

            if self._state == _ExtractorState.SEEKING_COLON:
                idx = _skip_json_whitespace(remaining)
                if idx == len(remaining):
                    return ""
                if remaining[idx] == ":":
                    remaining = remaining[idx + 1 :]
                    self._state = _ExtractorState.SEEKING_OPEN_QUOTE
                else:
                    remaining = remaining[idx:]
                    self._state = _ExtractorState.SEEKING_KEY
                continue

            if self._state == _ExtractorState.SEEKING_OPEN_QUOTE:
                idx = _skip_json_whitespace(remaining)
                if idx == len(remaining):
                    return ""
                if remaining[idx] == '"':
                    remaining = remaining[idx + 1 :]
                    self._state = _ExtractorState.IN_STRING
                else:
                    self._state = _ExtractorState.ABORTED
                    self._buf = ""
                    return ""
                continue

            if self._state == _ExtractorState.IN_STRING:
                return self._consume_string_chars(remaining)

            return ""

        return ""

    def _find_key_boundary(self) -> str | None:
        start = 0
        while True:
            idx = self._buf.find(self._key_marker, start)
            if idx == -1:
                if len(self._buf.encode("utf-8")) > _MAX_KEY_BUFFER_BYTES:
                    self._state = _ExtractorState.ABORTED
                    self._buf = ""
                return None
            if idx == 0 or self._buf[idx - 1] in _KEY_BOUNDARY_PREFIXES:
                rest = self._buf[idx + len(self._key_marker) :]
                self._buf = ""
                return rest
            start = idx + 1

    def _consume_string_chars(self, text: str) -> str:
        out: list[str] = []
        for ch in text:
            if self._state == _ExtractorState.DONE:
                break
            if self._unicode_buf is not None:
                self._unicode_buf += ch
                if len(self._unicode_buf) == 4:
                    try:
                        out.append(chr(int(self._unicode_buf, 16)))
                    except ValueError:
                        out.append("\\u" + self._unicode_buf)
                    self._unicode_buf = None
                continue
            if self._escape:
                self._escape = False
                if ch == "u":
                    self._unicode_buf = ""
                else:
                    out.append(_decode_json_escape(ch))
                continue
            if ch == "\\":
                self._escape = True
                continue
            if ch == '"':
                self._state = _ExtractorState.DONE
                break
            out.append(ch)
        return "".join(out)


def _skip_json_whitespace(text: str) -> int:
    idx = 0
    while idx < len(text) and text[idx] in _JSON_WHITESPACE:
        idx += 1
    return idx


def _decode_json_escape(ch: str) -> str:
    return {
        '"': '"',
        "\\": "\\",
        "/": "/",
        "b": "\b",
        "f": "\f",
        "n": "\n",
        "r": "\r",
        "t": "\t",
    }.get(ch, ch)


class _VerdictKind(StrEnum):
    VALID_ANSWER = "valid_answer"
    SEMANTIC_INVALID = "semantic_invalid"
    TRUNCATED = "truncated"
    RUNAWAY_WHITESPACE = "runaway_whitespace"
    RETRYABLE_TRANSPORT = "retryable_transport"
    FATAL_PROVIDER = "fatal_provider"


@dataclass(frozen=True, slots=True)
class _LegResult:
    slot_idx: int
    model_used: str
    completion: ModelCompletionDone | None = None
    error: BaseException | None = None
    emitted_delta: bool = False
    hedged: bool = False


@dataclass(frozen=True, slots=True)
class _LegDelta:
    leg_id: int
    slot_idx: int
    text_delta: str


@dataclass(frozen=True, slots=True)
class _LegDone:
    leg_id: int
    slot_idx: int
    model_used: str
    completion: ModelCompletionDone | None


@dataclass(frozen=True, slots=True)
class _LegError:
    leg_id: int
    slot_idx: int
    model_used: str
    error: BaseException


_LegEvent = _LegDelta | _LegDone | _LegError


@dataclass(frozen=True, slots=True)
class _AttemptVerdict:
    kind: _VerdictKind
    cited_answer: CitedAnswer | None = None
    error_message: str = ""
    raw_output: str = ""


@dataclass(frozen=True, slots=True)
class _LoopState:
    total_attempts: int = 0
    transport_retries_used: int = 0
    semantic_retries_used: int = 0
    last_error: str = ""
    last_raw_output: str = ""
    last_truncated: bool = False
    prefer_avoid_slot: int | None = None


@dataclass(frozen=True, slots=True)
class _StepDone:
    answer: CitedAnswer


@dataclass(frozen=True, slots=True)
class _StepRetry:
    next_state: _LoopState
    use_healing_messages: bool
    truncated: bool
    backoff_seconds: float


@dataclass(frozen=True, slots=True)
class _StepFail:
    failure_kind: FailureKind
    error_message: str


_NextStep = _StepDone | _StepRetry | _StepFail


def _provider_model_name(provider: ModelProvider) -> str:
    return str(
        getattr(provider, "llm_model", None)
        or getattr(provider, "model_id", None)
        or type(provider).__name__
    )


def _sampling_options_for_attempt(state: _LoopState, policy: GenerationPolicy) -> GenerationOptions:
    if state.total_attempts < 1:
        return GenerationOptions(temperature=0.0, frequency_penalty=0.0)
    scale = 1.0 if state.total_attempts == 1 else 1.5
    return GenerationOptions(
        temperature=min(2.0, policy.retry_temperature * scale),
        frequency_penalty=min(2.0, policy.retry_frequency_penalty * scale),
    )


def _classify_leg_result(
    leg: _LegResult,
    *,
    allowed_pages: frozenset[tuple[str, int]],
) -> _AttemptVerdict:
    if leg.error is not None:
        if isinstance(leg.error, TimeoutError):
            return _AttemptVerdict(
                kind=_VerdictKind.RETRYABLE_TRANSPORT,
                error_message=str(leg.error) or "Model stream timed out",
            )
        if isinstance(leg.error, ProviderError):
            if leg.error.kind == ProviderErrorKind.RUNAWAY_WHITESPACE:
                return _AttemptVerdict(
                    kind=_VerdictKind.RUNAWAY_WHITESPACE,
                    error_message=str(leg.error),
                )
            if leg.error.retryable:
                return _AttemptVerdict(
                    kind=_VerdictKind.RETRYABLE_TRANSPORT,
                    error_message=str(leg.error),
                )
            return _AttemptVerdict(
                kind=_VerdictKind.FATAL_PROVIDER,
                error_message=str(leg.error),
            )
        return _AttemptVerdict(
            kind=_VerdictKind.FATAL_PROVIDER,
            error_message=str(leg.error) or type(leg.error).__name__,
        )

    if leg.completion is not None and leg.completion.finish_reason == FinishReason.LENGTH:
        return _AttemptVerdict(
            kind=_VerdictKind.TRUNCATED,
            error_message="Model output was truncated at max_tokens (finish_reason=length)",
            raw_output=leg.completion.raw_json,
        )

    cited, error = _validate_completion(leg.completion, allowed_pages=allowed_pages)
    if cited is not None:
        return _AttemptVerdict(kind=_VerdictKind.VALID_ANSWER, cited_answer=cited)
    return _AttemptVerdict(
        kind=_VerdictKind.SEMANTIC_INVALID,
        error_message=error,
        raw_output=leg.completion.raw_json if leg.completion else "",
    )


def _decide_next_step(
    state: _LoopState,
    verdict: _AttemptVerdict,
    *,
    slot_idx: int,
    has_fallback_slots: bool,
    max_semantic_retries: int,
    policy: GenerationPolicy,
    remaining_deadline: float,
) -> _NextStep:
    if verdict.kind == _VerdictKind.VALID_ANSWER and verdict.cited_answer is not None:
        return _StepDone(answer=verdict.cited_answer)

    if remaining_deadline <= 0.0:
        return _StepFail(
            failure_kind=FailureKind.DEADLINE_EXCEEDED,
            error_message=f"Generation deadline exceeded: {verdict.error_message}",
        )

    if verdict.kind in (_VerdictKind.SEMANTIC_INVALID, _VerdictKind.TRUNCATED):
        if state.semantic_retries_used < max_semantic_retries:
            truncated = verdict.kind == _VerdictKind.TRUNCATED
            return _StepRetry(
                next_state=_LoopState(
                    total_attempts=state.total_attempts + 1,
                    transport_retries_used=state.transport_retries_used,
                    semantic_retries_used=state.semantic_retries_used + 1,
                    last_error=verdict.error_message,
                    last_raw_output=verdict.raw_output,
                    last_truncated=truncated,
                    prefer_avoid_slot=state.prefer_avoid_slot,
                ),
                use_healing_messages=True,
                truncated=truncated,
                backoff_seconds=0.0,
            )
        failure_kind = (
            FailureKind.TRUNCATION_EXHAUSTED
            if verdict.kind == _VerdictKind.TRUNCATED
            else FailureKind.VALIDATION_EXHAUSTED
        )
        return _StepFail(
            failure_kind=failure_kind,
            error_message=(
                f"Answer failed validation after {state.total_attempts + 1} attempts: "
                f"{verdict.error_message}"
            ),
        )

    if verdict.kind in (_VerdictKind.RETRYABLE_TRANSPORT, _VerdictKind.RUNAWAY_WHITESPACE):
        if state.transport_retries_used < policy.max_transport_retries:
            backoff = (
                0.0
                if verdict.kind == _VerdictKind.RUNAWAY_WHITESPACE
                else min(
                    policy.retry_backoff_max_seconds,
                    policy.retry_backoff_base_seconds * (2**state.transport_retries_used),
                )
            )
            return _StepRetry(
                next_state=_LoopState(
                    total_attempts=state.total_attempts + 1,
                    transport_retries_used=state.transport_retries_used + 1,
                    semantic_retries_used=state.semantic_retries_used,
                    last_error=verdict.error_message,
                    last_raw_output="",
                    last_truncated=False,
                    prefer_avoid_slot=slot_idx,
                ),
                use_healing_messages=False,
                truncated=False,
                backoff_seconds=min(backoff, remaining_deadline),
            )
        failure_kind = (
            FailureKind.RUNAWAY_GENERATION
            if verdict.kind == _VerdictKind.RUNAWAY_WHITESPACE
            else FailureKind.PROVIDER_EXHAUSTED
        )
        return _StepFail(
            failure_kind=failure_kind,
            error_message=verdict.error_message,
        )

    # FATAL_PROVIDER: switch to a fallback slot once per available transport retry
    if has_fallback_slots and state.transport_retries_used < policy.max_transport_retries:
        return _StepRetry(
            next_state=_LoopState(
                total_attempts=state.total_attempts + 1,
                transport_retries_used=state.transport_retries_used + 1,
                semantic_retries_used=state.semantic_retries_used,
                last_error=verdict.error_message,
                last_raw_output="",
                last_truncated=False,
                prefer_avoid_slot=slot_idx,
            ),
            use_healing_messages=False,
            truncated=False,
            backoff_seconds=0.0,
        )

    return _StepFail(
        failure_kind=FailureKind.PROVIDER_EXHAUSTED,
        error_message=verdict.error_message,
    )


def _advance_whitespace_count(
    delta: str,
    consecutive: int,
    *,
    max_allowed: int,
    model_name: str,
) -> int:
    for ch in delta:
        if ch.isspace():
            consecutive += 1
            if consecutive > max_allowed:
                raise ProviderError(
                    "Runaway whitespace detected in model stream",
                    kind=ProviderErrorKind.RUNAWAY_WHITESPACE,
                    retryable=True,
                    provider_model=model_name,
                )
        else:
            consecutive = 0
    return consecutive


async def _close_async_iterator(ait: object) -> None:
    aclose = getattr(ait, "aclose", None)
    if callable(aclose):
        with contextlib.suppress(Exception):
            await aclose()  # type: ignore[misc]


async def _cancel_other_legs(tasks: dict[int, asyncio.Task[None]], keep_leg_id: int) -> None:
    for lid, task in list(tasks.items()):
        if lid != keep_leg_id and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


async def _cancel_all_tasks(tasks: dict[int, asyncio.Task[None]]) -> None:
    for task in tasks.values():
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


async def _drain_winner_leg(
    queue: asyncio.Queue[_LegEvent],
    *,
    winner_leg_id: int,
    attempt: int,
    hedge_used: bool,
    circuit_registry: ProviderCircuitRegistry,
) -> AsyncIterator[AnswerDeltaEvent | _LegResult]:
    while True:
        event = await queue.get()
        if event.leg_id != winner_leg_id:
            continue
        if isinstance(event, _LegDelta):
            yield AnswerDeltaEvent(text_delta=event.text_delta, attempt=attempt)
        elif isinstance(event, _LegDone):
            yield _LegResult(
                slot_idx=event.slot_idx,
                model_used=event.model_used,
                completion=event.completion,
                emitted_delta=True,
                hedged=hedge_used,
            )
            return
        elif isinstance(event, _LegError):
            circuit_registry.record_transport_failure(event.slot_idx)
            yield _LegResult(
                slot_idx=event.slot_idx,
                model_used=event.model_used,
                error=event.error,
                emitted_delta=True,
                hedged=hedge_used,
            )
            return


def _load_visual_pages_sync(
    decision: GroundedEvidence,
    page_image_store: PageImageStore,
    max_visual_pages: int,
) -> list[tuple[str, int, bytes]]:
    target_pages: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for chunk in decision.chunks:
        key = (str(chunk.doc_id), chunk.page_number)
        if key in seen:
            continue
        if (
            VISUAL_CONTENT_HEADING not in chunk.content
            and not page_image_store.has_visual_elements(*key)
        ):
            continue
        seen.add(key)
        target_pages.append(key)
        if len(target_pages) >= max_visual_pages:
            break

    loaded_pages: list[tuple[str, int, bytes]] = []
    for doc_id, page_number in target_pages:
        png_bytes = page_image_store.load_page_png(doc_id, page_number)
        if png_bytes is not None:
            loaded_pages.append((doc_id, page_number, png_bytes))
    return loaded_pages


class QueryEngine:
    """Orchestrates retrieval, refusal gate enforcement, and Pydantic-validated generation."""

    def __init__(
        self,
        corpus: Corpus,
        provider: ModelProvider,
        *,
        fallback_providers: Sequence[ModelProvider] = (),
        visual_reader: QueryVisualReader | None = None,
        page_image_store: PageImageStore | None = None,
        max_visual_pages: int = 3,
        generation_policy: GenerationPolicy | None = None,
        circuit_registry: ProviderCircuitRegistry | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._corpus = corpus
        self._provider = provider
        self._providers: tuple[ModelProvider, ...] = (provider, *fallback_providers)
        self._max_retries = corpus.profile.max_healing_retries
        self._visual_reader = visual_reader
        self._page_image_store = page_image_store
        self._max_visual_pages = max(0, max_visual_pages)
        self._policy = generation_policy or GenerationPolicy()
        self._clock = clock
        self._circuit_registry = circuit_registry or ProviderCircuitRegistry(
            len(self._providers),
            failure_threshold=self._policy.circuit_failure_threshold,
            cooldown_seconds=self._policy.circuit_cooldown_seconds,
            clock=clock,
        )

    def ask(self, request: QueryRequest) -> QueryStream:
        """Execute one grounded query. Stream events via `async for` or `await .collect()`."""
        return QueryStream(lambda: self._execute(request))

    async def _inspect_visual_pages(
        self,
        decision: GroundedEvidence,
        *,
        deadline: float,
    ) -> str:
        if (
            not self._corpus.profile.enable_query_visual_reading
            or self._visual_reader is None
            or self._page_image_store is None
            or self._max_visual_pages <= 0
        ):
            return ""

        remaining_deadline = deadline - self._clock()
        visual_budget = min(self._policy.visual_inspection_budget_seconds, remaining_deadline * 0.4)
        if visual_budget <= 0.0:
            return ""

        visual_started = self._clock()
        try:
            loaded_pages = await asyncio.wait_for(
                asyncio.to_thread(
                    _load_visual_pages_sync,
                    decision,
                    self._page_image_store,
                    self._max_visual_pages,
                ),
                timeout=visual_budget,
            )
            if not loaded_pages:
                return ""

            remaining_visual_budget = visual_budget - (self._clock() - visual_started)
            if remaining_visual_budget <= 0.0:
                return ""

            result = await asyncio.wait_for(
                self._visual_reader.read_visual_pages(
                    query=decision.query,
                    pages=loaded_pages,
                ),
                timeout=remaining_visual_budget,
            )
            return result.strip()
        except (TimeoutError, ProviderError, Exception) as exc:
            _LOGGER.warning(
                "Query-time visual inspection failed; continuing with text chunks: %s: %s",
                type(exc).__name__,
                exc,
            )
            return ""

    async def _stream_single_leg(
        self,
        *,
        leg_id: int,
        slot_idx: int,
        messages: Sequence[ChatMessage],
        json_schema: dict[str, object],
        options: GenerationOptions,
        overall_deadline: float,
        queue: asyncio.Queue[_LegEvent],
    ) -> None:
        provider = self._providers[slot_idx]
        model_name = _provider_model_name(provider)
        extractor = IncrementalJsonAnswerExtractor()
        completion: ModelCompletionDone | None = None
        got_non_empty_delta = False
        consecutive_whitespace = 0
        attempt_deadline = min(overall_deadline, self._clock() + self._policy.attempt_timeout_seconds)
        ait: AsyncIterator[ModelStreamChunk] | None = None
        finished_cleanly = False

        try:
            ait = provider.stream_structured(messages, json_schema=json_schema, options=options)
            while True:
                remaining = attempt_deadline - self._clock()
                if remaining <= 0.0:
                    raise TimeoutError("Attempt timeout exceeded while streaming model output")
                phase_timeout = (
                    self._policy.chunk_timeout_seconds
                    if got_non_empty_delta
                    else self._policy.ttft_timeout_seconds
                )
                try:
                    chunk = await asyncio.wait_for(anext(ait), timeout=min(phase_timeout, remaining))
                except StopAsyncIteration:
                    break

                if isinstance(chunk, ModelTextDelta):
                    if chunk.delta:
                        got_non_empty_delta = True
                        consecutive_whitespace = _advance_whitespace_count(
                            chunk.delta,
                            consecutive_whitespace,
                            max_allowed=self._policy.max_consecutive_whitespace,
                            model_name=model_name,
                        )
                    answer_delta = extractor.feed(chunk.delta)
                    if answer_delta:
                        await queue.put(_LegDelta(leg_id=leg_id, slot_idx=slot_idx, text_delta=answer_delta))
                elif isinstance(chunk, ModelCompletionDone):
                    completion = chunk

            finished_cleanly = True
            await queue.put(
                _LegDone(
                    leg_id=leg_id,
                    slot_idx=slot_idx,
                    model_used=model_name,
                    completion=completion,
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            finished_cleanly = True
            await queue.put(
                _LegError(
                    leg_id=leg_id,
                    slot_idx=slot_idx,
                    model_used=model_name,
                    error=exc,
                )
            )
        finally:
            if ait is not None:
                await _close_async_iterator(ait)
            if not finished_cleanly:
                self._circuit_registry.release_probe(slot_idx)

    def _claim_next_slot(self, candidates: Sequence[int], start_pos: int = 0) -> tuple[int, int] | None:
        for idx in range(start_pos, len(candidates)):
            slot_idx = candidates[idx]
            if self._circuit_registry.claim_if_half_open(slot_idx):
                return slot_idx, idx + 1
        return None

    def _start_leg_task(
        self,
        *,
        leg_id: int,
        slot_idx: int,
        messages: Sequence[ChatMessage],
        json_schema: dict[str, object],
        options: GenerationOptions,
        overall_deadline: float,
        queue: asyncio.Queue[_LegEvent],
    ) -> asyncio.Task[None]:
        return asyncio.create_task(
            self._stream_single_leg(
                leg_id=leg_id,
                slot_idx=slot_idx,
                messages=messages,
                json_schema=json_schema,
                options=options,
                overall_deadline=overall_deadline,
                queue=queue,
            )
        )

    def _try_spawn_leg(
        self,
        *,
        leg_id: int,
        candidates: Sequence[int],
        start_pos: int,
        messages: Sequence[ChatMessage],
        json_schema: dict[str, object],
        options: GenerationOptions,
        overall_deadline: float,
        queue: asyncio.Queue[_LegEvent],
        tasks: dict[int, asyncio.Task[None]],
    ) -> int | None:
        claimed = self._claim_next_slot(candidates, start_pos)
        if claimed is None:
            return None
        slot_idx, next_pos = claimed
        tasks[leg_id] = self._start_leg_task(
            leg_id=leg_id,
            slot_idx=slot_idx,
            messages=messages,
            json_schema=json_schema,
            options=options,
            overall_deadline=overall_deadline,
            queue=queue,
        )
        return next_pos

    async def _run_hedged_attempt(
        self,
        *,
        attempt: int,
        candidates: Sequence[int],
        messages: Sequence[ChatMessage],
        json_schema: dict[str, object],
        options: GenerationOptions,
        overall_deadline: float,
    ) -> AsyncIterator[AnswerDeltaEvent | _LegResult]:
        queue: asyncio.Queue[_LegEvent] = asyncio.Queue()
        tasks: dict[int, asyncio.Task[None]] = {}
        next_cand_pos = self._try_spawn_leg(
            leg_id=0,
            candidates=candidates,
            start_pos=0,
            messages=messages,
            json_schema=json_schema,
            options=options,
            overall_deadline=overall_deadline,
            queue=queue,
            tasks=tasks,
        )
        if next_cand_pos is None:
            fallback_slot = candidates[0]
            yield _LegResult(
                slot_idx=fallback_slot,
                model_used=_provider_model_name(self._providers[fallback_slot]),
                error=ProviderError(
                    "All candidate provider slots are busy probing",
                    kind=ProviderErrorKind.CONNECTION,
                    retryable=True,
                ),
            )
            return

        hedge_used = False
        hedge_delay = self._policy.hedge_delay_seconds
        can_hedge = hedge_delay is not None and next_cand_pos < len(candidates)
        hedge_deadline = (self._clock() + hedge_delay) if hedge_delay is not None else float("inf")
        winner_leg_id: int | None = None

        try:
            active_legs = {0}
            while winner_leg_id is None:
                wait_timeout = (
                    max(0.0, hedge_deadline - self._clock())
                    if (can_hedge and not hedge_used)
                    else None
                )
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=wait_timeout)
                except TimeoutError:
                    spawned_pos = self._try_spawn_leg(
                        leg_id=1,
                        candidates=candidates,
                        start_pos=next_cand_pos,
                        messages=messages,
                        json_schema=json_schema,
                        options=options,
                        overall_deadline=overall_deadline,
                        queue=queue,
                        tasks=tasks,
                    )
                    if spawned_pos is not None:
                        next_cand_pos = spawned_pos
                        active_legs.add(1)
                        hedge_used = True
                    else:
                        can_hedge = False
                    continue

                if isinstance(event, _LegDelta):
                    winner_leg_id = event.leg_id
                    await _cancel_other_legs(tasks, winner_leg_id)
                    yield AnswerDeltaEvent(text_delta=event.text_delta, attempt=attempt)
                elif isinstance(event, _LegDone):
                    await _cancel_other_legs(tasks, event.leg_id)
                    yield _LegResult(
                        slot_idx=event.slot_idx,
                        model_used=event.model_used,
                        completion=event.completion,
                        emitted_delta=False,
                        hedged=hedge_used,
                    )
                    return
                elif isinstance(event, _LegError):
                    self._circuit_registry.record_transport_failure(event.slot_idx)
                    active_legs.discard(event.leg_id)
                    if can_hedge and not hedge_used:
                        spawned_pos = self._try_spawn_leg(
                            leg_id=1,
                            candidates=candidates,
                            start_pos=next_cand_pos,
                            messages=messages,
                            json_schema=json_schema,
                            options=options,
                            overall_deadline=overall_deadline,
                            queue=queue,
                            tasks=tasks,
                        )
                        if spawned_pos is not None:
                            next_cand_pos = spawned_pos
                            active_legs.add(1)
                            hedge_used = True
                            continue
                    if not active_legs:
                        yield _LegResult(
                            slot_idx=event.slot_idx,
                            model_used=event.model_used,
                            error=event.error,
                            emitted_delta=False,
                            hedged=hedge_used,
                        )
                        return

            async for item in _drain_winner_leg(
                queue,
                winner_leg_id=winner_leg_id,
                attempt=attempt,
                hedge_used=hedge_used,
                circuit_registry=self._circuit_registry,
            ):
                yield item
        finally:
            await _cancel_all_tasks(tasks)

    async def _execute(self, request: QueryRequest) -> AsyncIterator[QueryEvent]:
        started = perf_counter()
        deadline = self._clock() + self._policy.total_deadline_seconds

        try:
            decision = await self._corpus.retrieve(
                request.query,
                filters=request.filters,
                top_k=request.top_k,
            )
        except Exception as exc:
            empty_trace = RetrievalTrace(
                gate_passed=False,
                refusal_reason=None,
                max_dense_similarity=0.0,
                max_bm25_score=0.0,
                top_rrf_score=0.0,
                chunks=(),
            )
            yield RetrievalCompletedEvent(trace=empty_trace)
            yield FailedOutcome(
                error_message=f"Retrieval failed: {exc}",
                trace=empty_trace,
                attempts_used=0,
                failure_kind=FailureKind.RETRIEVAL_ERROR,
            )
            return

        if isinstance(decision, RefusedRetrieval):
            trace = RetrievalTrace(
                gate_passed=False,
                refusal_reason=decision.reason,
                max_dense_similarity=decision.max_dense_similarity,
                max_bm25_score=decision.max_bm25_score,
                top_rrf_score=decision.top_rrf_score,
                chunks=decision.candidates_inspected,
            )
            yield RetrievalCompletedEvent(trace=trace)
            yield RefusedOutcome(
                reason=decision.reason,
                trace=trace,
                refusal_message=_format_refusal_message(decision.reason, decision),
            )
            return

        trace = RetrievalTrace(
            gate_passed=True,
            refusal_reason=None,
            max_dense_similarity=decision.max_dense_similarity,
            max_bm25_score=decision.max_bm25_score,
            top_rrf_score=decision.top_rrf_score,
            chunks=decision.chunks,
        )
        yield RetrievalCompletedEvent(trace=trace)

        visual_analysis = await self._inspect_visual_pages(decision, deadline=deadline)
        base_messages = _build_grounded_messages(decision, visual_analysis=visual_analysis)
        active_messages = base_messages
        schema = CitedAnswer.model_json_schema()
        state = _LoopState()

        while True:
            remaining_deadline = deadline - self._clock()
            if remaining_deadline <= 0.0:
                yield FailedOutcome(
                    error_message=state.last_error or "Generation total deadline exceeded",
                    trace=trace,
                    attempts_used=state.total_attempts,
                    failure_kind=FailureKind.DEADLINE_EXCEEDED,
                )
                return

            attempt = state.total_attempts + 1
            candidates = self._circuit_registry.candidate_slots(
                prefer_avoid_slot=state.prefer_avoid_slot
            )
            options = _sampling_options_for_attempt(state, self._policy)
            leg_result: _LegResult | None = None

            async for item in self._run_hedged_attempt(
                attempt=attempt,
                candidates=candidates,
                messages=active_messages,
                json_schema=schema,
                options=options,
                overall_deadline=deadline,
            ):
                if isinstance(item, AnswerDeltaEvent):
                    yield item
                else:
                    leg_result = item

            assert leg_result is not None
            if leg_result.error is None:
                self._circuit_registry.record_success(leg_result.slot_idx)

            verdict = _classify_leg_result(leg_result, allowed_pages=decision.allowed_pages)
            step = _decide_next_step(
                state,
                verdict,
                slot_idx=leg_result.slot_idx,
                has_fallback_slots=len(self._providers) > 1,
                max_semantic_retries=self._max_retries,
                policy=self._policy,
                remaining_deadline=deadline - self._clock(),
            )

            if isinstance(step, _StepDone):
                elapsed_ms = (perf_counter() - started) * 1000.0
                yield AnsweredOutcome(
                    answer=step.answer,
                    trace=trace,
                    attempts_used=attempt,
                    total_latency_ms=elapsed_ms,
                    model_used=leg_result.model_used,
                    hedged=leg_result.hedged,
                )
                return

            if isinstance(step, _StepFail):
                yield FailedOutcome(
                    error_message=step.error_message,
                    trace=trace,
                    attempts_used=attempt,
                    failure_kind=step.failure_kind,
                )
                return

            state = step.next_state
            if step.use_healing_messages:
                active_messages = _build_bounded_healing_messages(
                    base_messages,
                    raw_output=state.last_raw_output,
                    validation_error=state.last_error,
                    max_raw_chars=self._policy.max_healing_raw_chars,
                    max_error_chars=self._policy.max_healing_error_chars,
                    truncated=step.truncated,
                )
            else:
                active_messages = base_messages

            yield RetryResetEvent(next_attempt=attempt + 1, validation_error=verdict.error_message)
            if step.backoff_seconds > 0.0:
                await asyncio.sleep(step.backoff_seconds)


def _validate_completion(
    completion: ModelCompletionDone | None,
    *,
    allowed_pages: frozenset[tuple[str, int]],
) -> tuple[CitedAnswer | None, str]:
    if completion is None or not completion.raw_json.strip():
        return None, "Model stream terminated without a JSON completion payload"
    try:
        cited = CitedAnswer.model_validate_json(
            completion.raw_json,
            context={"allowed_pages": allowed_pages},
        )
        return cited, ""
    except (ValidationError, json.JSONDecodeError, ValueError) as exc:
        return None, str(exc)


def _build_grounded_messages(
    evidence: GroundedEvidence,
    *,
    visual_analysis: str = "",
) -> list[ChatMessage]:
    context_blocks = [
        f"[doc_id={c.doc_id}, page={c.page_number}, has_table={c.has_table}]\n{c.content}"
        for c in evidence.chunks
    ]
    cleaned_visual = visual_analysis.strip()
    if cleaned_visual:
        context_blocks.insert(
            0,
            f"[Query-Time Visual Inspection of Original Page Images]\n{cleaned_visual}",
        )
    allowed_list = ", ".join(f"({doc}, p.{page})" for doc, page in sorted(evidence.allowed_pages))
    system = (
        "You are a precision financial document analyst. Answer strictly from the provided evidence "
        "excerpts. Return valid JSON matching the required schema with `answer` first, followed by "
        "`citations`. Every citation MUST use an exact (doc_id, page_number) pair from: "
        f"{allowed_list}. Keep each citation quote concise (under 400 characters) and verbatim from "
        "the evidence. List every distinct finding, entity, numerical threshold, and anatomical "
        "or technical sub-component mentioned in the evidence rather than summarizing selectively. "
        "Preserve table figures verbatim and never invent numbers or pages."
    )
    if cleaned_visual:
        system += (
            " When query-time visual inspection of original page images is provided alongside "
            "ingest-time visual transcriptions, prefer the direct visual inspection for chart "
            "values, trajectories, and diagram structure."
        )
    user = f"Question: {evidence.query}\n\nEvidence:\n\n" + "\n\n---\n\n".join(context_blocks)
    return [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content=user),
    ]


def _truncate_head_tail(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    marker = "\n...[truncated]...\n"
    if max_chars <= len(marker) + 2:
        return text[:max_chars]
    budget = max_chars - len(marker)
    head = budget // 2
    tail = budget - head
    return text[:head] + marker + text[-tail:]


def _build_bounded_healing_messages(
    base_messages: Sequence[ChatMessage],
    *,
    raw_output: str,
    validation_error: str,
    max_raw_chars: int,
    max_error_chars: int,
    truncated: bool = False,
) -> list[ChatMessage]:
    bounded_raw = _truncate_head_tail(raw_output, max_raw_chars) or "{}"
    bounded_error = _truncate_head_tail(validation_error, max_error_chars)
    concise_note = (
        " Your previous output was truncated at the token limit; keep the answer and citation "
        "quotes concise so the complete JSON object fits within the output budget."
        if truncated
        else ""
    )
    return [
        *base_messages,
        ChatMessage(role="assistant", content=bounded_raw),
        ChatMessage(
            role="user",
            content=(
                "Your previous JSON output failed strict schema/citation validation:\n"
                f"{bounded_error}\n\n"
                "Regenerate the complete JSON response fixing all validation errors and using "
                "ONLY the allowed (doc_id, page_number) pairs from the provided evidence."
                f"{concise_note}"
            ),
        ),
    ]


def _format_refusal_message(reason: RefusalReason, decision: RefusedRetrieval) -> str:
    if reason == RefusalReason.NO_CANDIDATE_CHUNKS:
        return (
            "I cannot answer this question because no matching passages were found in the indexed "
            "documents for your selected filters."
        )
    if reason == RefusalReason.LOW_RERANK_SCORE:
        score_str = (
            f"{decision.max_rerank_score:.4f}"
            if decision.max_rerank_score is not None
            else "n/a"
        )
        return (
            "I cannot answer this question from the indexed documents because the retrieved "
            f"passages fell below the cross-encoder relevance threshold (rerank score {score_str} "
            f"< {decision.thresholds.min_rerank_score:.2f})."
        )
    return (
        "I cannot answer this question from the indexed documents — the retrieved passages fell "
        f"below the relevance threshold (dense similarity {decision.max_dense_similarity:.2f} < "
        f"{decision.thresholds.min_dense_similarity:.2f}, BM25 {decision.max_bm25_score:.2f})."
    )
