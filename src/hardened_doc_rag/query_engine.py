"""Deep QueryEngine module owning refusal short-circuiting, streaming JSON extraction, and self-healing.

Exposes one entry point `ask()` returning a `QueryStream` handle so streaming callers
(FastAPI SSE, Chainlit UI) and batch callers (Eval, CLI) share one execution path.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable
from time import perf_counter

from pydantic import ValidationError

from hardened_doc_rag.corpus import Corpus
from hardened_doc_rag.types import (
    VISUAL_CONTENT_HEADING,
    AnswerDeltaEvent,
    AnsweredOutcome,
    ChatMessage,
    CitedAnswer,
    FailedOutcome,
    GroundedEvidence,
    ModelCompletionDone,
    ModelProvider,
    ModelTextDelta,
    PageImageStore,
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

__all__ = ["IncrementalJsonAnswerExtractor", "QueryEngine", "QueryStream"]

_LOGGER = logging.getLogger(__name__)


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
        self._buf = ""
        self._in_answer = False
        self._done = False
        self._escape = False
        self._unicode_buf: str | None = None
        self._key_marker = '"answer"'

    def feed(self, json_delta: str) -> str:
        if self._done or not json_delta:
            return ""

        if not self._in_answer:
            self._buf += json_delta
            idx = self._buf.find(self._key_marker)
            if idx == -1:
                return ""
            rest = self._buf[idx + len(self._key_marker) :]
            colon = rest.find(":")
            if colon == -1:
                return ""
            after_colon = rest[colon + 1 :].lstrip()
            if not after_colon.startswith('"'):
                return ""
            self._in_answer = True
            self._buf = ""
            return self._consume_string_chars(after_colon[1:])

        return self._consume_string_chars(json_delta)

    def _consume_string_chars(self, text: str) -> str:
        out: list[str] = []
        for ch in text:
            if self._done:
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
                self._done = True
                break
            out.append(ch)
        return "".join(out)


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


class QueryEngine:
    """Orchestrates retrieval, refusal gate enforcement, and Pydantic-validated generation."""

    def __init__(
        self,
        corpus: Corpus,
        provider: ModelProvider,
        *,
        visual_reader: QueryVisualReader | None = None,
        page_image_store: PageImageStore | None = None,
        max_visual_pages: int = 3,
    ) -> None:
        self._corpus = corpus
        self._provider = provider
        self._max_retries = corpus.profile.max_healing_retries
        self._visual_reader = visual_reader
        self._page_image_store = page_image_store
        self._max_visual_pages = max(0, max_visual_pages)

    def ask(self, request: QueryRequest) -> QueryStream:
        """Execute one grounded query. Stream events via `async for` or `await .collect()`."""
        return QueryStream(lambda: self._execute(request))

    async def _inspect_visual_pages(self, decision: GroundedEvidence) -> str:
        if (
            not self._corpus.profile.enable_query_visual_reading
            or self._visual_reader is None
            or self._page_image_store is None
            or self._max_visual_pages <= 0
        ):
            return ""

        try:
            target_pages: list[tuple[str, int]] = []
            seen: set[tuple[str, int]] = set()
            for chunk in decision.chunks:
                key = (str(chunk.doc_id), chunk.page_number)
                if key in seen:
                    continue
                if (
                    VISUAL_CONTENT_HEADING not in chunk.content
                    and not self._page_image_store.has_visual_elements(*key)
                ):
                    continue
                seen.add(key)
                target_pages.append(key)
                if len(target_pages) >= self._max_visual_pages:
                    break

            if not target_pages:
                return ""

            loaded_pages: list[tuple[str, int, bytes]] = []
            for doc_id, page_number in target_pages:
                png_bytes = self._page_image_store.load_page_png(doc_id, page_number)
                if png_bytes is not None:
                    loaded_pages.append((doc_id, page_number, png_bytes))

            if not loaded_pages:
                return ""

            return (
                await self._visual_reader.read_visual_pages(
                    query=decision.query,
                    pages=loaded_pages,
                )
            ).strip()
        except Exception as exc:
            _LOGGER.warning("Query-time visual inspection failed; continuing with text chunks: %s", exc)
            return ""

    async def _execute(self, request: QueryRequest) -> AsyncIterator[QueryEvent]:
        started = perf_counter()
        decision = await self._corpus.retrieve(
            request.query,
            filters=request.filters,
            top_k=request.top_k,
        )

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

        visual_analysis = await self._inspect_visual_pages(decision)
        messages = _build_grounded_messages(decision, visual_analysis=visual_analysis)
        schema = CitedAnswer.model_json_schema()
        last_error = ""

        for attempt in range(1, self._max_retries + 2):
            extractor = IncrementalJsonAnswerExtractor()
            completion: ModelCompletionDone | None = None

            async for chunk in self._provider.stream_structured(messages, json_schema=schema):
                if isinstance(chunk, ModelTextDelta):
                    answer_delta = extractor.feed(chunk.delta)
                    if answer_delta:
                        yield AnswerDeltaEvent(text_delta=answer_delta, attempt=attempt)
                elif isinstance(chunk, ModelCompletionDone):
                    completion = chunk

            cited, error = _validate_completion(completion, allowed_pages=decision.allowed_pages)
            if cited is not None:
                elapsed_ms = (perf_counter() - started) * 1000.0
                yield AnsweredOutcome(
                    answer=cited,
                    trace=trace,
                    attempts_used=attempt,
                    total_latency_ms=elapsed_ms,
                )
                return

            last_error = error
            if attempt <= self._max_retries:
                messages = _append_healing_turn(
                    messages,
                    raw_output=completion.raw_json if completion else "",
                    validation_error=last_error,
                )
                yield RetryResetEvent(next_attempt=attempt + 1, validation_error=last_error)

        yield FailedOutcome(
            error_message=f"Answer failed validation after {self._max_retries + 1} attempts: {last_error}",
            trace=trace,
            attempts_used=self._max_retries + 1,
        )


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
        f"{allowed_list}. Preserve table figures verbatim and never invent numbers or pages."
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


def _append_healing_turn(
    messages: list[ChatMessage],
    *,
    raw_output: str,
    validation_error: str,
) -> list[ChatMessage]:
    return [
        *messages,
        ChatMessage(role="assistant", content=raw_output or "{}"),
        ChatMessage(
            role="user",
            content=(
                "Your previous JSON output failed strict schema/citation validation:\n"
                f"{validation_error}\n\n"
                "Regenerate the complete JSON response fixing all validation errors and using "
                "ONLY the allowed (doc_id, page_number) pairs from the provided evidence."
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
