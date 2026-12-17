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
    min_rerank_score: float = 0.05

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


@dataclass(frozen=True, slots=True)
class AnsweredOutcome:
    answer: CitedAnswer
    trace: RetrievalTrace
    attempts_used: int
    total_latency_ms: float


@dataclass(frozen=True, slots=True)
class FailedOutcome:
    error_message: str
    trace: RetrievalTrace
    attempts_used: int


QueryOutcome = AnsweredOutcome | RefusedOutcome | FailedOutcome
QueryEvent = RetrievalCompletedEvent | AnswerDeltaEvent | RetryResetEvent | QueryOutcome


# --- Narrow external port for LLM & Embedding providers (zero SDK type leakage) ---

EmbedPurpose = Literal["document", "query"]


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
