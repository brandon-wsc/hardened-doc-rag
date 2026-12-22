"""Core domain types, declarative V1/V2/V3 profiles, and narrow external ports.

All external payloads (raw PDFs, SQL rows, LLM JSON, HTTP inputs) are parsed into
these types at module boundaries. Downstream logic trusts these invariants unconditionally.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal, NewType, Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

VECTOR_DIMENSIONS = 1536
VISUAL_CONTENT_HEADING = "### Visual Content (Charts & Figures)"

DocId = NewType("DocId", str)
DomainId = NewType("DomainId", str)
StagingId = NewType("StagingId", UUID)
ChunkId = NewType("ChunkId", UUID)
Sha256Hex = NewType("Sha256Hex", str)
SessionId = NewType("SessionId", str)

Vector = tuple[float, ...]


class ProfileName(StrEnum):
    """Benchmark ablation and runtime profiles.

    Production entry points default to V3_HARDENED. V1 and V2 isolate
    UniDoc-Bench ablation runs in Postgres without contaminating production data.
    """

    V1_NAIVE = "v1_naive"
    V2_HYBRID_TABLE = "v2_hybrid_table"
    V3_HARDENED = "v3_hardened"


@dataclass(frozen=True, slots=True)
class ProfileConfig:
    """Single source of truth for V1 / V2 / V3 behavior across ingest, retrieval, and generation."""

    name: ProfileName
    enable_quarantine: bool
    enable_dedup: bool
    preserve_tables: bool
    use_hybrid_rrf: bool
    enforce_refusal_gate: bool
    max_healing_retries: int
    enable_vlm_captioning: bool = False
    enable_reranker: bool = False
    enable_query_visual_reading: bool = False
    enable_adjacent_page_expansion: bool = False
    max_adjacent_chunks: int = 8
    top_k: int = 8
    rrf_k: int = 60
    max_chunk_tokens: int = 512
    prose_overlap_tokens: int = 64


PROFILES: Mapping[ProfileName, ProfileConfig] = {
    ProfileName.V1_NAIVE: ProfileConfig(
        name=ProfileName.V1_NAIVE,
        enable_quarantine=False,
        enable_dedup=False,
        preserve_tables=False,
        use_hybrid_rrf=False,
        enforce_refusal_gate=False,
        max_healing_retries=0,
    ),
    ProfileName.V2_HYBRID_TABLE: ProfileConfig(
        name=ProfileName.V2_HYBRID_TABLE,
        enable_quarantine=False,
        enable_dedup=False,
        preserve_tables=True,
        use_hybrid_rrf=True,
        enforce_refusal_gate=False,
        max_healing_retries=0,
    ),
    ProfileName.V3_HARDENED: ProfileConfig(
        name=ProfileName.V3_HARDENED,
        enable_quarantine=True,
        enable_dedup=True,
        preserve_tables=True,
        use_hybrid_rrf=True,
        enforce_refusal_gate=True,
        max_healing_retries=2,
        enable_vlm_captioning=True,
        enable_reranker=True,
        enable_query_visual_reading=True,
        enable_adjacent_page_expansion=True,
    ),
}


class StagingStatus(StrEnum):
    """Mirrors doc_staging.status check constraint in sql/schema.sql."""

    PENDING = "PENDING"
    CLEANED = "CLEANED"
    QUARANTINED = "QUARANTINED"
    INDEXED = "INDEXED"


class QuarantineReason(StrEnum):
    """Exhaustive reasons a document container or page is excluded from document_chunks."""

    UNPARSEABLE_CONTAINER = "unparseable_container"
    EMPTY_PAGE = "empty_page"
    INSUFFICIENT_TEXT = "insufficient_text"
    CORRUPTED_ENCODING = "corrupted_encoding"
    MALFORMED_STRUCTURE = "malformed_structure"
    EXACT_DUPLICATE = "exact_duplicate"
    NEAR_DUPLICATE = "near_duplicate"


class RefusalReason(StrEnum):
    """Deterministic pre-LLM short-circuit reasons."""

    NO_CANDIDATE_CHUNKS = "no_candidate_chunks"
    BELOW_RELEVANCE_THRESHOLD = "below_relevance_threshold"
    LOW_RERANK_SCORE = "low_rerank_score"


@dataclass(frozen=True, slots=True)
class PdfSource:
    """Boundary input for ingestion."""

    doc_id: DocId
    domain: DomainId
    raw_bytes: bytes
    source_name: str = ""

    def __post_init__(self) -> None:
        if not self.doc_id:
            raise ValueError("doc_id must be non-empty")
        if not self.domain:
            raise ValueError("domain must be non-empty")
        if not self.raw_bytes:
            raise ValueError("raw_bytes must be non-empty")


@dataclass(frozen=True, slots=True)
class CleanedPage:
    """Page that passed deterministic quality and dedup gates. Only this type may be chunked."""

    staging_id: StagingId
    doc_id: DocId
    domain: DomainId
    page_number: int
    file_sha256: Sha256Hex
    content_sha256: Sha256Hex
    markdown: str
    minhash_signature: bytes | None = None

    def __post_init__(self) -> None:
        if self.page_number < 1:
            raise ValueError("CleanedPage requires page_number >= 1")
        if not self.markdown.strip():
            raise ValueError("CleanedPage requires non-empty markdown")


@dataclass(frozen=True, slots=True)
class QuarantinedPage:
    """Page or whole document rejected before chunking. Carries no chunkable markdown."""

    staging_id: StagingId
    doc_id: DocId
    domain: DomainId
    page_number: int  # 0 when whole-PDF container parsing fails
    file_sha256: Sha256Hex
    content_sha256: Sha256Hex
    reason: QuarantineReason
    detail: str


PageOutcome = CleanedPage | QuarantinedPage


@dataclass(frozen=True, slots=True)
class VerifiedChunk:
    """Chunk produced exclusively by Corpus chunking; preserves Markdown tables intact."""

    chunk_id: ChunkId
    staging_id: StagingId
    doc_id: DocId
    page_number: int
    chunk_index: int
    domain: DomainId
    has_table: bool
    content: str
    oversized_table: bool = False

    def __post_init__(self) -> None:
        if self.page_number < 1:
            raise ValueError("VerifiedChunk requires page_number >= 1")
        if not self.content.strip():
            raise ValueError("VerifiedChunk requires non-empty content")


@dataclass(frozen=True, slots=True)
class SearchFilter:
    """Optional metadata predicates pushed into the SQL hybrid query."""

    domain: DomainId | None = None
    doc_id: DocId | None = None
    has_table: bool | None = None


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """Retrieved evidence unit carrying explicit ranking and calibration scores."""

    chunk_id: ChunkId
    doc_id: DocId
    page_number: int
    domain: DomainId
    has_table: bool
    content: str
    dense_similarity: float
    bm25_score: float
    rrf_score: float
    dense_rank: int | None = None
    lexical_rank: int | None = None
    rerank_score: float | None = None


@dataclass(frozen=True, slots=True)
class RelevanceThresholds:
    """Calibrated absolute floor used by the deterministic refusal gate."""

    min_dense_similarity: float = 0.38
    lexical_rescue_dense_floor: float = 0.22
    lexical_rescue_min_bm25: float = 0.28
    min_rerank_score: float = 0.15

    def passes(self, max_dense_similarity: float, max_bm25_score: float) -> bool:
        passes_dense = max_dense_similarity >= self.min_dense_similarity
        passes_lexical = (
            max_dense_similarity >= self.lexical_rescue_dense_floor
            and max_bm25_score >= self.lexical_rescue_min_bm25
        )
        return passes_dense or passes_lexical

    def passes_rerank(self, max_rerank_score: float) -> bool:
        return max_rerank_score >= self.min_rerank_score


@dataclass(frozen=True, slots=True)
class RefusedRetrieval:
    """Terminal retrieval outcome when evidence fails the deterministic gate."""

    query: str
    reason: RefusalReason
    max_dense_similarity: float
    max_bm25_score: float
    top_rrf_score: float
    thresholds: RelevanceThresholds
    candidates_inspected: tuple[ScoredChunk, ...] = ()
    max_rerank_score: float | None = None


@dataclass(frozen=True, slots=True)
class GroundedEvidence:
    """Non-empty, gate-approved evidence. Only this type may enter LLM generation."""

    query: str
    chunks: tuple[ScoredChunk, ...]
    max_dense_similarity: float
    max_bm25_score: float
    top_rrf_score: float
    thresholds: RelevanceThresholds
    gate_bypassed: bool = False  # True only for V1/V2 eval ablations

    def __post_init__(self) -> None:
        if not self.chunks:
            raise ValueError("GroundedEvidence requires at least one chunk")
        if not self.gate_bypassed and not self.thresholds.passes(
            self.max_dense_similarity, self.max_bm25_score
        ):
            raise ValueError(
                "GroundedEvidence invariant violated: retrieval scores below refusal thresholds"
            )
        if not self.gate_bypassed:
            rerank_scores = [c.rerank_score for c in self.chunks if c.rerank_score is not None]
            if rerank_scores and not self.thresholds.passes_rerank(max(rerank_scores)):
                raise ValueError(
                    "GroundedEvidence invariant violated: rerank score below refusal threshold"
                )

    @property
    def allowed_pages(self) -> frozenset[tuple[str, int]]:
        return frozenset((str(c.doc_id), c.page_number) for c in self.chunks)


RetrievalDecision = GroundedEvidence | RefusedRetrieval


class Citation(BaseModel):
    """Single verifiable page citation inside a structured LLM answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=600)

    @field_validator("quote", mode="before")
    @classmethod
    def _normalize_and_truncate_quote(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        cleaned = value.strip()
        if len(cleaned) > 600:
            return cleaned[:597].rstrip() + "..."
        return cleaned


class CitedAnswer(BaseModel):
    """Structured output contract validated by Pydantic v2 after generation.

    Field order is intentional: `answer` comes first so incremental JSON
    streaming emits answer prose before citations close the object.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)
    confidence_note: str | None = None

    @field_validator("answer")
    @classmethod
    def _reject_blank_answer(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("answer must contain non-whitespace prose")
        return value

    @model_validator(mode="after")
    def _verify_citations_against_evidence(self, info: ValidationInfo) -> CitedAnswer:
        ctx = info.context or {}
        allowed: frozenset[tuple[str, int]] | None = ctx.get("allowed_pages")
        if allowed is not None:
            ungrounded = [
                (c.doc_id, c.page_number)
                for c in self.citations
                if (c.doc_id, c.page_number) not in allowed
            ]
            if ungrounded:
                raise ValueError(
                    f"Hallucinated citation(s) {ungrounded}; "
                    f"allowed (doc_id, page_number) pairs: {sorted(allowed)}"
                )
        return self


@dataclass(frozen=True, slots=True)
class QueryRequest:
    """Canonical query input shared by FastAPI SSE, Chainlit UI, and Eval."""

    query: str
    filters: SearchFilter = field(default_factory=SearchFilter)
    top_k: int = 8

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("query must be non-empty")
        if not 1 <= self.top_k <= 30:
            raise ValueError("top_k must be between 1 and 30")


@dataclass(frozen=True, slots=True)
class RetrievalTrace:
    """Observability payload exposed to SSE headers, Chainlit cl.Step, and Eval."""

    gate_passed: bool
    refusal_reason: RefusalReason | None
    max_dense_similarity: float
    max_bm25_score: float
    top_rrf_score: float
    chunks: tuple[ScoredChunk, ...]


@dataclass(frozen=True, slots=True)
class RetrievalCompletedEvent:
    trace: RetrievalTrace


@dataclass(frozen=True, slots=True)
class AnswerDeltaEvent:
    text_delta: str
    attempt: int


@dataclass(frozen=True, slots=True)
class RetryResetEvent:
    next_attempt: int
    validation_error: str


@dataclass(frozen=True, slots=True)
class RefusedOutcome:
    reason: RefusalReason
    trace: RetrievalTrace
    refusal_message: str


class FailureKind(StrEnum):
    """Terminal failure classification for generation and retrieval outcomes."""

    RETRIEVAL_ERROR = "retrieval_error"
    VALIDATION_EXHAUSTED = "validation_exhausted"
    PROVIDER_EXHAUSTED = "provider_exhausted"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    TRUNCATION_EXHAUSTED = "truncation_exhausted"
    RUNAWAY_GENERATION = "runaway_generation"


@dataclass(frozen=True, slots=True)
class AnsweredOutcome:
    answer: CitedAnswer
    trace: RetrievalTrace
    attempts_used: int
    total_latency_ms: float
    model_used: str = ""
    hedged: bool = False


@dataclass(frozen=True, slots=True)
class FailedOutcome:
    error_message: str
    trace: RetrievalTrace
    attempts_used: int
    failure_kind: FailureKind = FailureKind.VALIDATION_EXHAUSTED


QueryOutcome = AnsweredOutcome | RefusedOutcome | FailedOutcome
QueryEvent = RetrievalCompletedEvent | AnswerDeltaEvent | RetryResetEvent | QueryOutcome


# --- Narrow external port for LLM & Embedding providers (zero SDK type leakage) ---

EmbedPurpose = Literal["document", "query"]


class FinishReason(StrEnum):
    """Normalized provider completion finish reason."""

    STOP = "stop"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    TOOL_CALLS = "tool_calls"
    UNKNOWN = "unknown"


class ProviderErrorKind(StrEnum):
    """Classified provider transport or stream failure mode."""

    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    SERVER_ERROR = "server_error"
    CLIENT_REJECTED = "client_rejected"
    RUNAWAY_WHITESPACE = "runaway_whitespace"
    UNKNOWN = "unknown"


class ProviderError(Exception):
    """Typed error raised across the ModelProvider boundary."""

    def __init__(
        self,
        message: str,
        *,
        kind: ProviderErrorKind,
        retryable: bool,
        status_code: int | None = None,
        provider_model: str = "",
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.status_code = status_code
        self.provider_model = provider_model


def advance_whitespace_count(
    delta: str,
    consecutive: int,
    *,
    limit: int,
    model_id: str,
) -> int:
    """Track consecutive whitespace across stream deltas and abort runaway degeneration."""
    for ch in delta:
        if ch.isspace():
            consecutive += 1
            if consecutive > limit:
                raise ProviderError(
                    f"Aborted runaway whitespace degeneration after "
                    f"{consecutive} consecutive whitespace chars",
                    kind=ProviderErrorKind.RUNAWAY_WHITESPACE,
                    retryable=True,
                    provider_model=model_id,
                )
        else:
            consecutive = 0
    return consecutive


@dataclass(frozen=True, slots=True)
class GenerationOptions:
    """Per-attempt sampling parameters passed to ModelProvider.stream_structured."""

    temperature: float = 0.0
    frequency_penalty: float = 0.0


@dataclass(frozen=True, slots=True)
class GenerationPolicy:
    """Fault-tolerance, timeout, hedging, and retry policy for generation."""

    total_deadline_seconds: float = 60.0
    ttft_timeout_seconds: float = 10.0
    chunk_timeout_seconds: float = 8.0
    attempt_timeout_seconds: float = 25.0
    hedge_delay_seconds: float | None = 3.5
    visual_inspection_budget_seconds: float = 20.0
    max_transport_retries: int = 2
    retry_backoff_base_seconds: float = 0.25
    retry_backoff_max_seconds: float = 2.0
    circuit_failure_threshold: int = 3
    circuit_cooldown_seconds: float = 30.0
    max_consecutive_whitespace: int = 256
    max_healing_raw_chars: int = 1600
    max_healing_error_chars: int = 600
    retry_temperature: float = 0.2
    retry_frequency_penalty: float = 0.2

    def __post_init__(self) -> None:
        positive_timeouts = (
            ("total_deadline_seconds", self.total_deadline_seconds),
            ("ttft_timeout_seconds", self.ttft_timeout_seconds),
            ("chunk_timeout_seconds", self.chunk_timeout_seconds),
            ("attempt_timeout_seconds", self.attempt_timeout_seconds),
            ("visual_inspection_budget_seconds", self.visual_inspection_budget_seconds),
            ("circuit_cooldown_seconds", self.circuit_cooldown_seconds),
        )
        for name, value in positive_timeouts:
            if value <= 0.0:
                raise ValueError(f"{name} must be > 0")
        if self.hedge_delay_seconds is not None and self.hedge_delay_seconds <= 0.0:
            raise ValueError("hedge_delay_seconds must be > 0 when set")

        non_negative = (
            ("max_transport_retries", self.max_transport_retries),
            ("retry_backoff_base_seconds", self.retry_backoff_base_seconds),
            ("retry_backoff_max_seconds", self.retry_backoff_max_seconds),
            ("max_consecutive_whitespace", self.max_consecutive_whitespace),
            ("max_healing_raw_chars", self.max_healing_raw_chars),
            ("max_healing_error_chars", self.max_healing_error_chars),
            ("retry_frequency_penalty", self.retry_frequency_penalty),
        )
        for name, value in non_negative:
            if value < 0:
                raise ValueError(f"{name} must be >= 0")

        if not 0.0 <= self.retry_temperature <= 2.0:
            raise ValueError("retry_temperature must be between 0.0 and 2.0")
        if self.circuit_failure_threshold < 1:
            raise ValueError("circuit_failure_threshold must be >= 1")


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class ModelTextDelta:
    delta: str


@dataclass(frozen=True, slots=True)
class ModelCompletionDone:
    raw_json: str
    input_tokens: int = 0
    output_tokens: int = 0
    finish_reason: FinishReason = FinishReason.STOP


ModelStreamChunk = ModelTextDelta | ModelCompletionDone


@runtime_checkable
class ModelProvider(Protocol):
    """Single narrow adapter boundary for OpenAI-compatible (OpenRouter / OpenAI) or test fakes."""

    @property
    def dimensions(self) -> int:
        """Embedding vector width; must equal VECTOR_DIMENSIONS (1536)."""
        ...

    async def embed(self, texts: Sequence[str], *, purpose: EmbedPurpose) -> list[Vector]:
        """Embed text batches for either document indexing or query lookup."""
        ...

    def stream_structured(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any],
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[ModelStreamChunk]:
        """Stream JSON constrained by json_schema, ending with ModelCompletionDone."""
        ...


@runtime_checkable
class PageVisualDescriber(Protocol):
    """Narrow adapter boundary for VLM chart/figure extraction on image-bearing PDF pages."""

    @property
    def model_id(self) -> str:
        """Vision model identifier used to partition disk caches."""
        ...

    async def describe_page(
        self,
        *,
        image_png: bytes,
        page_number: int,
    ) -> str:
        """Return structured Markdown for charts/figures on the page, or 'NO_VISUAL_DATA'."""
        ...


@runtime_checkable
class PageImageStore(Protocol):
    """Narrow adapter boundary for loading rendered PNGs of original PDF pages."""

    def has_visual_elements(self, doc_id: str, page_number: int) -> bool:
        """Return True when the PDF page contains charts, figures, or non-trivial visual graphics."""
        ...

    def load_page_png(self, doc_id: str, page_number: int) -> bytes | None:
        """Return PNG bytes for 1-indexed page_number of doc_id, or None if unavailable."""
        ...


@runtime_checkable
class QueryVisualReader(Protocol):
    """Narrow adapter boundary for query-time VLM inspection of retrieved visual PDF pages."""

    @property
    def model_id(self) -> str:
        """Vision model identifier."""
        ...

    async def read_visual_pages(
        self,
        *,
        query: str,
        pages: Sequence[tuple[str, int, bytes]],
    ) -> str:
        """Inspect rendered (doc_id, page_number, png_bytes) pages to answer query."""
        ...


@dataclass(frozen=True, slots=True)
class RerankResult:
    """Single reranked candidate index and relevance score returned by a ChunkReranker."""

    index: int
    relevance_score: float


@runtime_checkable
class ChunkReranker(Protocol):
    """Narrow adapter boundary for second-stage cross-encoder chunk reranking."""

    @property
    def model_id(self) -> str:
        """Reranker model identifier."""
        ...

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int,
    ) -> list[RerankResult]:
        """Score and rank candidate document texts for query, returning up to top_n results."""
        ...


@dataclass(frozen=True, slots=True)
class AuthIdentity:
    session_id: SessionId
    issued_at: datetime
    expires_at: datetime
