"""Deep Corpus module owning document lifecycle, quarantine, chunking, and hybrid retrieval.

All storage invariants, PDF fallback extraction, MinHash deduplication, table-preserving
chunking, and deterministic refusal gating stay behind this module interface.
Pure domain transforms are exported for direct, mock-free unit testing.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import io
import json
import logging
import multiprocessing
import os
import re
import struct
import time
from collections import Counter
from collections.abc import Callable, Container, Iterable, Iterator, Sequence, Sized
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import uuid4

from datasketch import MinHash, MinHashLSH

from hardened_doc_rag.types import (
    PROFILES,
    VECTOR_DIMENSIONS,
    VISUAL_CONTENT_HEADING,
    ChunkId,
    ChunkReranker,
    CleanedPage,
    DocId,
    DomainId,
    GroundedEvidence,
    ModelProvider,
    PageOutcome,
    PageVisualDescriber,
    PdfSource,
    ProfileConfig,
    ProfileName,
    QuarantinedPage,
    QuarantineReason,
    RefusalReason,
    RefusedRetrieval,
    RelevanceThresholds,
    RetrievalDecision,
    ScoredChunk,
    SearchFilter,
    Sha256Hex,
    StagingId,
    VerifiedChunk,
)

__all__ = [
    "HNSW_VECTOR_INDEX_NAME",
    "Corpus",
    "CorpusStatusSummary",
    "DiskCachedPdfExtractor",
    "DiskCachedVisualDescriber",
    "DoclingOcrMode",
    "DocumentIngestStatus",
    "ExtractedRawPage",
    "HeadingBlock",
    "HnswIndexMode",
    "IngestReport",
    "MarkdownBlock",
    "ParserUnavailableError",
    "PdfReadFailure",
    "PreparseDocumentResult",
    "PreparseReport",
    "PreparseStatus",
    "ProseBlock",
    "QuarantineRecord",
    "TableBlock",
    "VectorIndexRebuildResult",
    "build_dense_retrieval_sql",
    "build_hybrid_retrieval_sql",
    "build_lexical_tsquery",
    "build_minhash",
    "chunk_naive_fixed",
    "chunk_preserving_tables",
    "compact_markdown_table",
    "compute_sha256",
    "deserialize_minhash",
    "drop_vector_index",
    "evaluate_post_rerank_gate",
    "evaluate_refusal_gate",
    "has_image_placeholders",
    "inspect_page",
    "merge_visual_description",
    "parse_markdown_blocks",
    "preparse_pdfs",
    "rebuild_vector_index",
    "select_adjacent_page_targets",
    "serialize_minhash",
    "validate_maintenance_work_mem",
]

MINHASH_NUM_PERM = 128
MINHASH_LSH_THRESHOLD = 0.85
MINHASH_SCHEME = "affine64"
MIN_TEXT_CHARS = 40
MAX_GARBLED_RATIO = 0.05

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_IMAGE_PLACEHOLDER_RE = re.compile(r"<!--\s*image\s*-->", re.IGNORECASE)
_OUTER_MD_FENCE_RE = re.compile(r"^```(?:markdown|md)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)
_NO_VISUAL_DATA_SENTINEL = "NO_VISUAL_DATA"
_LEXICAL_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_LEXICAL_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "between", "by",
        "can", "did", "do", "does", "for", "from", "had", "has", "have", "how",
        "in", "into", "is", "it", "its", "many", "more", "most", "much", "of",
        "on", "or", "over", "specifically", "such", "than", "that", "the",
        "their", "them", "there", "these", "they", "this", "those", "to",
        "under", "was", "were", "what", "when", "where", "which", "who", "why",
        "will", "with", "would",
    }
)

_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"
_HNSW_ITERATIVE_SCAN_SQL = "SET LOCAL hnsw.iterative_scan = relaxed_order"
HNSW_VECTOR_INDEX_NAME = "idx_chunks_embedding_hnsw"
_MAINTENANCE_WORK_MEM_RE = re.compile(r"^[1-9][0-9]{0,5}(?:kB|MB|GB|TB)$")
_HNSW_CREATE_INDEX_DDL_RE = re.compile(
    r"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+idx_chunks_embedding_hnsw\b[^;]*;",
    re.IGNORECASE | re.DOTALL,
)
_INDEX_STATUS_SQL = """
SELECT i.indisvalid
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_index i ON i.indexrelid = c.oid
WHERE n.nspname = current_schema()
  AND c.relname = %s
"""
logger = logging.getLogger(__name__)


class ParserUnavailableError(RuntimeError):
    """Raised when Docling is required for PDF extraction but is not installed."""


class HnswIndexMode(StrEnum):
    """Lifecycle mode for the PostgreSQL HNSW vector index during bulk ingest."""

    KEEP = "keep"
    DEFER = "defer"
    SKIP = "skip"


class DoclingOcrMode(StrEnum):
    """OCR strategy for `preparse_pdfs` (two-pass smart OCR vs always on/off)."""

    AUTO = "auto"
    ON = "on"
    OFF = "off"


_SPARSE_PAGE_CHAR_THRESHOLD = 50
_SPARSE_DOCUMENT_RATIO_THRESHOLD = 0.5
DEFAULT_PREPARSE_BATCH_SIZE = 16


@dataclass(frozen=True, slots=True)
class VectorIndexRebuildResult:
    index_name: str
    status: Literal["rebuilt", "already_valid"]
    concurrently: bool
    maintenance_work_mem: str | None
    elapsed_seconds: float


PreparseStatus = Literal["parsed", "cached", "failed"]


@dataclass(frozen=True, slots=True)
class PreparseDocumentResult:
    doc_id: DocId
    source_path: str
    status: PreparseStatus
    file_sha256: Sha256Hex | None = None
    page_count: int = 0
    error: str | None = None
    ocr_used: bool = False


@dataclass(frozen=True, slots=True)
class _PreparsePassOutcome:
    result: PreparseDocumentResult
    needs_ocr: bool = False


@dataclass(frozen=True, slots=True)
class PreparseReport:
    cache_dir: str
    workers: int
    documents: tuple[PreparseDocumentResult, ...]
    ocr_mode: DoclingOcrMode = DoclingOcrMode.AUTO
    batch_size: int = DEFAULT_PREPARSE_BATCH_SIZE

    @property
    def total_documents(self) -> int:
        return len(self.documents)

    @property
    def parsed_documents(self) -> int:
        return sum(1 for d in self.documents if d.status == "parsed")

    @property
    def ocr_documents(self) -> int:
        return sum(1 for d in self.documents if d.status == "parsed" and d.ocr_used)

    @property
    def cached_documents(self) -> int:
        return sum(1 for d in self.documents if d.status == "cached")

    @property
    def failed_documents(self) -> int:
        return sum(1 for d in self.documents if d.status == "failed")

    @property
    def total_pages(self) -> int:
        return sum(d.page_count for d in self.documents)


def validate_maintenance_work_mem(value: str) -> str:
    cleaned = value.strip()
    if not _MAINTENANCE_WORK_MEM_RE.match(cleaned):
        raise ValueError(
            f"Invalid maintenance_work_mem {value!r}; expected a positive size like '256MB' or '1GB'"
        )
    return cleaned


def _strip_hnsw_index_ddl(ddl: str) -> str:
    return _HNSW_CREATE_INDEX_DDL_RE.sub("", ddl)


def _build_filter_where(profile: ProfileName, filters: SearchFilter) -> tuple[str, list[Any]]:
    """Build a dynamic WHERE clause without nullable `(%s IS NULL OR ...)` predicates."""
    clauses = ["profile = %s"]
    params: list[Any] = [profile.value]
    if filters.domain is not None:
        clauses.append("domain = %s")
        params.append(str(filters.domain))
    if filters.doc_id is not None:
        clauses.append("doc_id = %s")
        params.append(str(filters.doc_id))
    if filters.has_table is not None:
        clauses.append("has_table = %s")
        params.append(filters.has_table)
    return " AND ".join(clauses), params


def build_hybrid_retrieval_sql(
    *,
    profile: ProfileName,
    filters: SearchFilter,
    vec_literal: str,
    lexical_query: str,
    candidate_k: int,
    rrf_k: int,
    sql_limit: int,
) -> tuple[str, tuple[Any, ...]]:
    """Build hybrid RRF SQL with separate dense/lexical CTEs so HNSW and GIN indexes apply."""
    where_sql, filter_params = _build_filter_where(profile, filters)
    dist_expr = f"(embedding::halfvec({VECTOR_DIMENSIONS}) <=> %s::halfvec({VECTOR_DIMENSIONS}))"

    if lexical_query:
        sql = f"""
WITH dense AS (
    SELECT
        chunk_id,
        ROW_NUMBER() OVER (ORDER BY {dist_expr} ASC) AS dense_rank
    FROM document_chunks
    WHERE {where_sql}
    ORDER BY {dist_expr} ASC
    LIMIT %s
),
lexical AS (
    SELECT
        chunk_id,
        ts_rank_cd(content_tsv, to_tsquery('english', %s), 1 | 32) AS bm25_score,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(content_tsv, to_tsquery('english', %s), 1 | 32) DESC
        ) AS lexical_rank
    FROM document_chunks
    WHERE {where_sql}
      AND content_tsv @@ to_tsquery('english', %s)
    ORDER BY bm25_score DESC
    LIMIT %s
),
combined AS (
    SELECT
        COALESCE(d.chunk_id, l.chunk_id) AS chunk_id,
        COALESCE(l.bm25_score, 0.0) AS bm25_score,
        d.dense_rank,
        l.lexical_rank,
        (
            COALESCE(1.0 / (%s + d.dense_rank), 0.0)
            + COALESCE(1.0 / (%s + l.lexical_rank), 0.0)
        ) AS rrf_score
    FROM dense d
    FULL OUTER JOIN lexical l USING (chunk_id)
)
SELECT
    dc.chunk_id,
    dc.doc_id,
    dc.page_number,
    dc.domain,
    dc.has_table,
    dc.content,
    1.0 - (dc.embedding <=> %s::vector) AS dense_similarity,
    c.bm25_score,
    c.dense_rank,
    c.lexical_rank,
    c.rrf_score
FROM combined c
JOIN document_chunks dc USING (chunk_id)
ORDER BY c.rrf_score DESC, dc.chunk_id ASC
LIMIT %s;
"""
        params: tuple[Any, ...] = (
            vec_literal,
            *filter_params,
            vec_literal,
            candidate_k,
            lexical_query,
            lexical_query,
            *filter_params,
            lexical_query,
            candidate_k,
            rrf_k,
            rrf_k,
            vec_literal,
            sql_limit,
        )
        return sql, params

    sql = f"""
WITH dense AS (
    SELECT
        chunk_id,
        ROW_NUMBER() OVER (ORDER BY {dist_expr} ASC) AS dense_rank
    FROM document_chunks
    WHERE {where_sql}
    ORDER BY {dist_expr} ASC
    LIMIT %s
)
SELECT
    dc.chunk_id,
    dc.doc_id,
    dc.page_number,
    dc.domain,
    dc.has_table,
    dc.content,
    1.0 - (dc.embedding <=> %s::vector) AS dense_similarity,
    0.0::double precision AS bm25_score,
    d.dense_rank,
    NULL::bigint AS lexical_rank,
    1.0 / (%s + d.dense_rank) AS rrf_score
FROM dense d
JOIN document_chunks dc USING (chunk_id)
ORDER BY rrf_score DESC, dc.chunk_id ASC
LIMIT %s;
"""
    params = (
        vec_literal,
        *filter_params,
        vec_literal,
        candidate_k,
        vec_literal,
        rrf_k,
        sql_limit,
    )
    return sql, params


def build_dense_retrieval_sql(
    *,
    profile: ProfileName,
    filters: SearchFilter,
    vec_literal: str,
    sql_limit: int,
) -> tuple[str, tuple[Any, ...]]:
    """Build dense-only SQL using the halfvec HNSW index with exact float32 rescoring."""
    where_sql, filter_params = _build_filter_where(profile, filters)
    dist_expr = f"(embedding::halfvec({VECTOR_DIMENSIONS}) <=> %s::halfvec({VECTOR_DIMENSIONS}))"
    sql = f"""
WITH dense AS (
    SELECT
        chunk_id,
        ROW_NUMBER() OVER (ORDER BY {dist_expr} ASC) AS dense_rank
    FROM document_chunks
    WHERE {where_sql}
    ORDER BY {dist_expr} ASC
    LIMIT %s
)
SELECT
    dc.chunk_id,
    dc.doc_id,
    dc.page_number,
    dc.domain,
    dc.has_table,
    dc.content,
    1.0 - (dc.embedding <=> %s::vector) AS dense_similarity,
    0.0::double precision AS bm25_score,
    d.dense_rank,
    NULL::bigint AS lexical_rank,
    1.0 - (dc.embedding <=> %s::vector) AS rrf_score
FROM dense d
JOIN document_chunks dc USING (chunk_id)
ORDER BY d.dense_rank ASC;
"""
    params: tuple[Any, ...] = (
        vec_literal,
        *filter_params,
        vec_literal,
        sql_limit,
        vec_literal,
        vec_literal,
    )
    return sql, params

_ADJACENT_PAGES_SQL = """
SELECT chunk_id, doc_id, page_number, domain, has_table, content
FROM document_chunks
WHERE profile = %s
  AND doc_id = %s
  AND page_number = ANY(%s)
  AND (%s::text IS NULL OR domain = %s)
  AND (%s::boolean IS NULL OR has_table = %s)
ORDER BY page_number ASC, chunk_index ASC;
"""


@dataclass(frozen=True, slots=True)
class DocumentIngestStatus:
    doc_id: DocId
    file_sha256: Sha256Hex | None
    skipped_idempotent: bool
    indexed_pages: int
    quarantined_pages: int
    chunks_written: int
    quarantine_breakdown: dict[QuarantineReason, int]
    parser_breakdown: dict[str, int] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True, slots=True)
class PdfReadFailure:
    doc_id: DocId
    cause: OSError


def _format_exception(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _next_source(
    iterator: Iterator[PdfSource | PdfReadFailure],
) -> PdfSource | PdfReadFailure | None:
    return next(iterator, None)


def _failed_document_status(doc_id: DocId, *, error: str) -> DocumentIngestStatus:
    return DocumentIngestStatus(
        doc_id=doc_id,
        file_sha256=None,
        skipped_idempotent=False,
        indexed_pages=0,
        quarantined_pages=0,
        chunks_written=0,
        quarantine_breakdown={},
        error=error,
    )


@dataclass(slots=True)
class _DocumentIngestProgress:
    file_sha256: Sha256Hex
    indexed_pages: int = 0
    chunks_written: int = 0
    quarantine_counts: Counter[QuarantineReason] = field(default_factory=Counter)
    parser_breakdown: dict[str, int] = field(default_factory=dict)

    def failed_status(self, doc_id: DocId, error: str) -> DocumentIngestStatus:
        return DocumentIngestStatus(
            doc_id=doc_id,
            file_sha256=self.file_sha256,
            skipped_idempotent=False,
            indexed_pages=self.indexed_pages,
            quarantined_pages=sum(self.quarantine_counts.values()),
            chunks_written=self.chunks_written,
            quarantine_breakdown=dict(self.quarantine_counts),
            parser_breakdown=dict(self.parser_breakdown),
            error=error,
        )


class _DocumentIngestFailed(Exception):
    def __init__(self, cause: Exception, status: DocumentIngestStatus) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.status = status


@dataclass(frozen=True, slots=True)
class IngestReport:
    profile: ProfileName
    documents: tuple[DocumentIngestStatus, ...]

    @property
    def total_indexed_pages(self) -> int:
        return sum(d.indexed_pages for d in self.documents)

    @property
    def total_quarantined_pages(self) -> int:
        return sum(d.quarantined_pages for d in self.documents)

    @property
    def failed_documents(self) -> int:
        return sum(1 for d in self.documents if d.error is not None)

    @property
    def parser_breakdown(self) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for doc in self.documents:
            counts.update(doc.parser_breakdown)
        return dict(counts)


@dataclass(frozen=True, slots=True)
class QuarantineRecord:
    staging_id: StagingId
    doc_id: DocId
    page_number: int
    domain: DomainId
    reason: QuarantineReason
    detail: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class CorpusStatusSummary:
    profile: ProfileName
    indexed_pages: int
    quarantined_pages: int
    total_chunks: int
    table_chunks: int
    recent_quarantines: tuple[QuarantineRecord, ...]


@dataclass(frozen=True, slots=True)
class ExtractedRawPage:
    page_number: int
    markdown: str
    parser_used: str  # "docling" | "pymupdf_pdfplumber"


class PdfExtractor(Protocol):
    async def extract_pages(self, source: PdfSource) -> list[ExtractedRawPage]: ...


@dataclass(frozen=True, slots=True)
class HeadingBlock:
    level: int
    raw_markdown: str


@dataclass(frozen=True, slots=True)
class TableBlock:
    """Atomic Markdown pipe table; never split across chunks."""

    raw_markdown: str


@dataclass(frozen=True, slots=True)
class ProseBlock:
    raw_markdown: str


MarkdownBlock = HeadingBlock | TableBlock | ProseBlock


# ---------------------------------------------------------------------------
# Pure domain transforms (zero DB / network / framework dependencies)
# ---------------------------------------------------------------------------


def compute_sha256(data: bytes) -> Sha256Hex:
    return Sha256Hex(hashlib.sha256(data).hexdigest())


def build_minhash(text: str, *, num_perm: int = MINHASH_NUM_PERM) -> MinHash:
    """Build a deterministic MinHash over 5-word shingles (or individual words if short)."""
    mh = MinHash(num_perm=num_perm, scheme=MINHASH_SCHEME)
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if len(words) < 5:
        shingles = words or [""]
    else:
        shingles = [" ".join(words[i : i + 5]) for i in range(len(words) - 4)]
    for shingle in shingles:
        mh.update(shingle.encode("utf-8"))
    return mh


def serialize_minhash(mh: MinHash) -> bytes:
    values = [int(v) for v in mh.hashvalues]
    return struct.pack(f">{len(values)}Q", *values)


def deserialize_minhash(blob: bytes, *, num_perm: int = MINHASH_NUM_PERM) -> MinHash:
    values = struct.unpack(f">{num_perm}Q", blob)
    return MinHash(num_perm=num_perm, hashvalues=list(values), scheme=MINHASH_SCHEME)


def build_lexical_tsquery(query: str, *, max_terms: int = 24) -> str:
    """Build an OR-joined PostgreSQL `to_tsquery('english', ...)` expression from natural language.

    Avoids `websearch_to_tsquery` AND-ing every word of a long question (which returns 0 hits
    whenever any single phrasing word is absent from the document). Every emitted token matches
    `[A-Za-z0-9]+`, making the expression safe for `to_tsquery`.
    """
    seen: set[str] = set()
    terms: list[str] = []
    for raw in _LEXICAL_TOKEN_RE.findall(query):
        token = raw.lower()
        if len(token) < 2 and not token.isdigit():
            continue
        if token in _LEXICAL_STOPWORDS or token in seen:
            continue
        seen.add(token)
        terms.append(token)
        if len(terms) >= max_terms:
            break
    return " | ".join(terms)


def _compact_sep_cell(cell: str) -> str:
    stripped = cell.strip()
    left = ":" if stripped.startswith(":") else ""
    right = ":" if stripped.endswith(":") else ""
    return f"{left}---{right}"


def compact_markdown_table(table_md: str) -> str:
    """Strip excess Docling column padding and separator dashes from a Markdown pipe table."""
    out_lines: list[str] = []
    for raw_line in table_md.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        inner = stripped.strip("|")
        cells = inner.split("|")
        if _TABLE_SEP_RE.match(stripped):
            compacted = [_compact_sep_cell(c) for c in cells]
        else:
            compacted = [_MULTI_SPACE_RE.sub(" ", c.strip()) for c in cells]
        out_lines.append("| " + " | ".join(compacted) + " |")
    return "\n".join(out_lines)


def _strip_image_placeholders(text: str) -> tuple[str, int]:
    """Remove Docling `<!-- image -->` HTML comments and return `(remaining_text, count)`."""
    cleaned, count = _IMAGE_PLACEHOLDER_RE.subn("", text)
    return cleaned.strip(), count


def has_image_placeholders(markdown: str) -> bool:
    """Return True when Docling emitted one or more `<!-- image -->` placeholders."""
    return bool(_IMAGE_PLACEHOLDER_RE.search(markdown))


def merge_visual_description(markdown: str, visual_description: str) -> str:
    """Merge VLM chart/figure Markdown into an extracted page without breaking quarantine.

    When the VLM returns empty text or `NO_VISUAL_DATA`, the original Markdown is returned
    unchanged so decorative image-only pages with < 40 prose chars remain quarantined.
    """
    desc = visual_description.strip()
    fence_match = _OUTER_MD_FENCE_RE.match(desc)
    if fence_match:
        desc = fence_match.group(1).strip()
    if not desc or desc.upper().startswith(_NO_VISUAL_DATA_SENTINEL):
        return markdown

    prose_only, _ = _strip_image_placeholders(markdown)
    visual_section = f"{VISUAL_CONTENT_HEADING}\n\n{desc}"
    if not prose_only:
        return visual_section
    return f"{prose_only}\n\n{visual_section}"


def _garbled_char_ratio(text: str) -> float:
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 1.0
    bad = sum(1 for ch in non_ws if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\t\n\r"))
    return bad / len(non_ws)


def _is_pipe_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.count("|") >= 2


def _has_malformed_table(markdown: str) -> bool:
    """Detect pipe-table separator rows that have no preceding pipe header row."""
    lines = markdown.splitlines()
    for idx, line in enumerate(lines):
        if _TABLE_SEP_RE.match(line) and (idx == 0 or not _is_pipe_row(lines[idx - 1])):
            return True
    return False


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def parse_markdown_blocks(markdown: str) -> list[MarkdownBlock]:
    """Segment Markdown into Heading, indivisible Table, and Prose blocks."""
    lines = markdown.splitlines()
    blocks: list[MarkdownBlock] = []
    prose_buf: list[str] = []
    idx = 0

    def flush_prose() -> None:
        if prose_buf:
            text = "\n".join(prose_buf).strip()
            if text:
                blocks.append(ProseBlock(raw_markdown=text))
            prose_buf.clear()

    while idx < len(lines):
        line = lines[idx]
        if not line.strip():
            flush_prose()
            idx += 1
            continue

        heading_match = _HEADING_RE.match(line.strip())
        if heading_match:
            flush_prose()
            blocks.append(HeadingBlock(level=len(heading_match.group(1)), raw_markdown=line.strip()))
            idx += 1
            continue

        if _is_pipe_row(line) and idx + 1 < len(lines) and _TABLE_SEP_RE.match(lines[idx + 1]):
            flush_prose()
            table_lines = [line.rstrip(), lines[idx + 1].rstrip()]
            idx += 2
            while idx < len(lines) and _is_pipe_row(lines[idx]):
                table_lines.append(lines[idx].rstrip())
                idx += 1
            blocks.append(TableBlock(raw_markdown=compact_markdown_table("\n".join(table_lines))))
            continue

        prose_buf.append(line.rstrip())
        idx += 1

    flush_prose()
    return blocks


def _split_prose_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    words = text.split()
    if len(words) <= max_tokens:
        return [text]
    step = max(1, max_tokens - overlap_tokens)
    return [" ".join(words[i : i + max_tokens]) for i in range(0, len(words), step)]


_TABLE_CAPTION_RE = re.compile(
    r"^(?:"
    r"(?:table|schedule|exhibit|appendix|panel|statement|summary)\b"
    r"|\((?:in\s+|as\s+of\s+|rupees\b|usd\b|\$|€|£|%|millions?\b|thousands?\b|billions?\b)"
    r"|for\s+the\s+(?:year|half\s+year|six\s+months|quarter|period)\s+ended\b"
    r")",
    re.IGNORECASE,
)
_TABLE_FOOTNOTE_RE = re.compile(
    r"^(?:"
    r"(?:sources?|notes?|footnotes?)\s*[:.]"
    r"|\d+/\s+"
    r"|\[\d+\]\s+"
    r"|[*†‡§]\s+"
    r"|-\s*\d+\.\d+\s+"
    r"|\([a-z]\)\s+"
    r"|[a-z]\)\s+"
    r")",
    re.IGNORECASE,
)
_MAX_TABLE_CAPTION_TOKENS = 80
_MAX_TABLE_CAPTION_BLOCKS = 3
_MAX_TABLE_FOOTNOTE_TOKENS = 220


def _is_table_caption_block(text: str) -> bool:
    stripped = text.strip()
    if not stripped or _estimate_tokens(stripped) > _MAX_TABLE_CAPTION_TOKENS:
        return False
    first_line = stripped.splitlines()[0].strip()
    return bool(_TABLE_CAPTION_RE.match(first_line))


def _is_table_footnote_block(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    first_line = stripped.splitlines()[0].strip()
    return bool(_TABLE_FOOTNOTE_RE.match(first_line))


def _bind_table_context(blocks: Sequence[MarkdownBlock]) -> list[MarkdownBlock]:
    """Attach adjacent caption/unit prefixes and footnote/source suffixes to TableBlocks."""
    out: list[MarkdownBlock] = []
    idx = 0
    total = len(blocks)

    while idx < total:
        block = blocks[idx]
        if not isinstance(block, TableBlock):
            out.append(block)
            idx += 1
            continue

        captions: list[str] = []
        caption_tokens = 0
        while (
            out
            and len(captions) < _MAX_TABLE_CAPTION_BLOCKS
            and isinstance(out[-1], ProseBlock)
            and _is_table_caption_block(out[-1].raw_markdown)
        ):
            cand_tokens = _estimate_tokens(out[-1].raw_markdown)
            if caption_tokens + cand_tokens > _MAX_TABLE_CAPTION_TOKENS:
                break
            captions.append(out.pop().raw_markdown)
            caption_tokens += cand_tokens
        captions.reverse()

        footnotes: list[str] = []
        footnote_tokens = 0
        look = idx + 1
        while look < total and isinstance(blocks[look], ProseBlock):
            cand_text = blocks[look].raw_markdown
            if not _is_table_footnote_block(cand_text):
                break
            cand_tokens = _estimate_tokens(cand_text)
            if footnote_tokens + cand_tokens > _MAX_TABLE_FOOTNOTE_TOKENS:
                break
            footnotes.append(cand_text)
            footnote_tokens += cand_tokens
            look += 1

        if captions or footnotes:
            combined = "\n\n".join([*captions, block.raw_markdown, *footnotes])
            out.append(TableBlock(raw_markdown=combined))
        else:
            out.append(block)
        idx = look

    return out


class _ChunkAccumulator:
    """Internal stateful packer for chunk_preserving_tables."""

    def __init__(self, page: CleanedPage, *, max_tokens: int) -> None:
        self._page = page
        self._max_tokens = max_tokens
        self.chunks: list[VerifiedChunk] = []
        self._parts: list[str] = []
        self._tokens = 0
        self._has_table = False
        self._heading_stack: list[tuple[int, str]] = []
        self._pending_headings: list[str] = []

    def set_heading(self, level: int, raw_markdown: str) -> None:
        while self._heading_stack and self._heading_stack[-1][0] >= level:
            self._heading_stack.pop()
        self._heading_stack.append((level, raw_markdown))
        if self._parts:
            self._pending_headings.append(raw_markdown)

    @property
    def heading_breadcrumb(self) -> str | None:
        if not self._heading_stack:
            return None
        return "\n".join(text for _, text in self._heading_stack)

    def emit(self, content: str, *, has_table: bool, oversized: bool = False) -> None:
        cleaned = content.strip()
        if not cleaned:
            return
        self.chunks.append(
            VerifiedChunk(
                chunk_id=ChunkId(uuid4()),
                staging_id=self._page.staging_id,
                doc_id=self._page.doc_id,
                page_number=self._page.page_number,
                chunk_index=len(self.chunks),
                domain=self._page.domain,
                has_table=has_table,
                content=cleaned,
                oversized_table=oversized,
            )
        )

    def flush(self) -> None:
        if self._parts:
            self.emit("\n\n".join(self._parts), has_table=self._has_table)
            self._parts.clear()
            self._tokens = 0
            self._has_table = False
        self._pending_headings.clear()

    def _append_unit(self, text: str, *, is_table: bool) -> None:
        unit_tokens = _estimate_tokens(text)
        pending_text = "\n".join(self._pending_headings) if self._pending_headings else ""
        pending_tokens = _estimate_tokens(pending_text) if pending_text else 0
        if self._parts and self._tokens + pending_tokens + unit_tokens > self._max_tokens:
            self.flush()
        if not self._parts:
            breadcrumb = self.heading_breadcrumb
            if breadcrumb:
                self._parts.append(breadcrumb)
                self._tokens = _estimate_tokens(breadcrumb)
            self._pending_headings.clear()
        elif pending_text:
            self._parts.append(pending_text)
            self._tokens += pending_tokens
            self._pending_headings.clear()
        self._parts.append(text)
        self._tokens += unit_tokens
        self._has_table = self._has_table or is_table

    def add_table(self, table_md: str) -> None:
        if _estimate_tokens(table_md) > self._max_tokens:
            self.flush()
            breadcrumb = self.heading_breadcrumb
            prefix = f"{breadcrumb}\n\n" if breadcrumb else ""
            self.emit(f"{prefix}{table_md}", has_table=True, oversized=True)
            return
        self._append_unit(table_md, is_table=True)

    def add_prose(self, text: str, *, overlap_tokens: int) -> None:
        for piece in _split_prose_text(text, self._max_tokens, overlap_tokens):
            self._append_unit(piece, is_table=False)


def chunk_preserving_tables(
    page: CleanedPage,
    *,
    max_tokens: int = 512,
    prose_overlap_tokens: int = 64,
) -> list[VerifiedChunk]:
    """Pack Markdown blocks into VerifiedChunks while keeping every TableBlock intact."""
    acc = _ChunkAccumulator(page, max_tokens=max_tokens)
    for block in _bind_table_context(parse_markdown_blocks(page.markdown)):
        if isinstance(block, HeadingBlock):
            acc.set_heading(block.level, block.raw_markdown)
        elif isinstance(block, TableBlock):
            acc.add_table(block.raw_markdown)
        else:
            acc.add_prose(block.raw_markdown, overlap_tokens=prose_overlap_tokens)

    acc.flush()
    if not acc.chunks and acc.heading_breadcrumb:
        acc.emit(acc.heading_breadcrumb, has_table=False)
    return acc.chunks


def chunk_naive_fixed(
    page: CleanedPage,
    *,
    max_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[VerifiedChunk]:
    """Fixed token-window baseline for V1_NAIVE ablation (ignores table boundaries)."""
    pieces = _split_prose_text(page.markdown, max_tokens, overlap_tokens)
    return [
        VerifiedChunk(
            chunk_id=ChunkId(uuid4()),
            staging_id=page.staging_id,
            doc_id=page.doc_id,
            page_number=page.page_number,
            chunk_index=idx,
            domain=page.domain,
            has_table=("|" in piece and "---" in piece),
            content=piece.strip(),
        )
        for idx, piece in enumerate(pieces)
        if piece.strip()
    ]


def _make_quarantined(
    *,
    staging_id: StagingId,
    source: PdfSource,
    page_number: int,
    file_sha256: Sha256Hex,
    content_sha256: Sha256Hex,
    reason: QuarantineReason,
    detail: str,
) -> QuarantinedPage:
    return QuarantinedPage(
        staging_id=staging_id,
        doc_id=source.doc_id,
        domain=source.domain,
        page_number=page_number,
        file_sha256=file_sha256,
        content_sha256=content_sha256,
        reason=reason,
        detail=detail,
    )


def inspect_page(
    raw: ExtractedRawPage,
    *,
    source: PdfSource,
    file_sha256: Sha256Hex,
    profile: ProfileConfig,
    exact_seen: Container[Sha256Hex],
    lsh_index: MinHashLSH | None = None,
) -> PageOutcome:
    """Deterministic page quality and deduplication gate.

    Returns CleanedPage | QuarantinedPage. Quarantined pages carry no markdown
    and cannot be passed into chunking.
    """
    staging_id = StagingId(uuid4())
    normalized = raw.markdown.strip()
    content_sha = compute_sha256(normalized.encode("utf-8"))

    if not normalized:
        return _make_quarantined(
            staging_id=staging_id,
            source=source,
            page_number=raw.page_number,
            file_sha256=file_sha256,
            content_sha256=content_sha,
            reason=QuarantineReason.EMPTY_PAGE,
            detail="Extracted page contains no text",
        )

    blocks = parse_markdown_blocks(normalized)
    has_table = any(isinstance(b, TableBlock) for b in blocks)

    if profile.enable_quarantine:
        prose_text, image_count = _strip_image_placeholders(normalized)
        if len(prose_text) < MIN_TEXT_CHARS and not has_table:
            detail = (
                f"Image-only page ({image_count} image placeholder(s), "
                f"{len(prose_text)} prose chars < {MIN_TEXT_CHARS})"
                if image_count > 0
                else f"Only {len(prose_text)} chars extracted (< {MIN_TEXT_CHARS})"
            )
            return _make_quarantined(
                staging_id=staging_id,
                source=source,
                page_number=raw.page_number,
                file_sha256=file_sha256,
                content_sha256=content_sha,
                reason=QuarantineReason.INSUFFICIENT_TEXT,
                detail=detail,
            )
        garbled = _garbled_char_ratio(normalized)
        if garbled > MAX_GARBLED_RATIO:
            return _make_quarantined(
                staging_id=staging_id,
                source=source,
                page_number=raw.page_number,
                file_sha256=file_sha256,
                content_sha256=content_sha,
                reason=QuarantineReason.CORRUPTED_ENCODING,
                detail=f"Garbled character ratio {garbled:.2%} exceeds {MAX_GARBLED_RATIO:.0%}",
            )
        if _has_malformed_table(normalized):
            return _make_quarantined(
                staging_id=staging_id,
                source=source,
                page_number=raw.page_number,
                file_sha256=file_sha256,
                content_sha256=content_sha,
                reason=QuarantineReason.MALFORMED_STRUCTURE,
                detail="Malformed Markdown table separator without valid pipe header",
            )

    mh = build_minhash(normalized)
    mh_bytes = serialize_minhash(mh)

    if profile.enable_dedup:
        if content_sha in exact_seen:
            return _make_quarantined(
                staging_id=staging_id,
                source=source,
                page_number=raw.page_number,
                file_sha256=file_sha256,
                content_sha256=content_sha,
                reason=QuarantineReason.EXACT_DUPLICATE,
                detail=f"Exact content SHA-256 duplicate ({content_sha[:12]})",
            )
        if lsh_index is not None and lsh_index.query(mh):
            return _make_quarantined(
                staging_id=staging_id,
                source=source,
                page_number=raw.page_number,
                file_sha256=file_sha256,
                content_sha256=content_sha,
                reason=QuarantineReason.NEAR_DUPLICATE,
                detail="Near-duplicate page matched MinHash LSH (>= 0.85 Jaccard)",
            )

    return CleanedPage(
        staging_id=staging_id,
        doc_id=source.doc_id,
        domain=source.domain,
        page_number=raw.page_number,
        file_sha256=file_sha256,
        content_sha256=content_sha,
        markdown=normalized,
        minhash_signature=mh_bytes,
    )


def evaluate_refusal_gate(
    query: str,
    chunks: Sequence[ScoredChunk],
    thresholds: RelevanceThresholds,
    *,
    enforce_gate: bool = True,
) -> RetrievalDecision:
    """Deterministic refusal gate separating ranking (RRF) from calibrated relevance."""
    if not chunks:
        return RefusedRetrieval(
            query=query,
            reason=RefusalReason.NO_CANDIDATE_CHUNKS,
            max_dense_similarity=0.0,
            max_bm25_score=0.0,
            top_rrf_score=0.0,
            thresholds=thresholds,
        )

    max_dense = max(c.dense_similarity for c in chunks)
    max_bm25 = max(c.bm25_score for c in chunks)
    top_rrf = max(c.rrf_score for c in chunks)

    if not enforce_gate:
        return GroundedEvidence(
            query=query,
            chunks=tuple(chunks),
            max_dense_similarity=max_dense,
            max_bm25_score=max_bm25,
            top_rrf_score=top_rrf,
            thresholds=thresholds,
            gate_bypassed=True,
        )

    if thresholds.passes(max_dense, max_bm25):
        return GroundedEvidence(
            query=query,
            chunks=tuple(chunks),
            max_dense_similarity=max_dense,
            max_bm25_score=max_bm25,
            top_rrf_score=top_rrf,
            thresholds=thresholds,
        )

    return RefusedRetrieval(
        query=query,
        reason=RefusalReason.BELOW_RELEVANCE_THRESHOLD,
        max_dense_similarity=max_dense,
        max_bm25_score=max_bm25,
        top_rrf_score=top_rrf,
        thresholds=thresholds,
        candidates_inspected=tuple(chunks),
    )


def evaluate_post_rerank_gate(
    decision: GroundedEvidence,
    reranked_chunks: Sequence[ScoredChunk],
    *,
    enforce_gate: bool = True,
) -> RetrievalDecision:
    """Second-stage deterministic refusal gate using cross-encoder rerank scores."""
    rerank_scores = [c.rerank_score for c in reranked_chunks if c.rerank_score is not None]
    if (
        rerank_scores
        and enforce_gate
        and not decision.gate_bypassed
        and not decision.thresholds.passes_rerank(max(rerank_scores))
    ):
        return RefusedRetrieval(
            query=decision.query,
            reason=RefusalReason.LOW_RERANK_SCORE,
            max_dense_similarity=decision.max_dense_similarity,
            max_bm25_score=decision.max_bm25_score,
            top_rrf_score=decision.top_rrf_score,
            max_rerank_score=max(rerank_scores),
            thresholds=decision.thresholds,
            candidates_inspected=tuple(reranked_chunks),
        )

    return GroundedEvidence(
        query=decision.query,
        chunks=tuple(reranked_chunks),
        max_dense_similarity=decision.max_dense_similarity,
        max_bm25_score=decision.max_bm25_score,
        top_rrf_score=decision.top_rrf_score,
        thresholds=decision.thresholds,
        gate_bypassed=decision.gate_bypassed or not enforce_gate,
    )


def select_adjacent_page_targets(
    chunks: Sequence[ScoredChunk],
) -> tuple[DocId, tuple[int, ...]] | None:
    """Pick the dominant document and ranked adjacent pages (`page ± 1`) not yet retrieved."""
    if not chunks:
        return None

    doc_counts: Counter[DocId] = Counter(chunk.doc_id for chunk in chunks)
    dominant_doc_id = max(doc_counts.items(), key=lambda item: item[1])[0]

    present_pages: set[int] = set()
    ordered_pages: list[int] = []
    for chunk in chunks:
        if chunk.doc_id == dominant_doc_id and chunk.page_number not in present_pages:
            present_pages.add(chunk.page_number)
            ordered_pages.append(chunk.page_number)

    seen_adjacent: set[int] = set()
    adjacent_pages: list[int] = []
    for page in ordered_pages:
        for candidate in (page - 1, page + 1):
            if candidate >= 1 and candidate not in present_pages and candidate not in seen_adjacent:
                seen_adjacent.add(candidate)
                adjacent_pages.append(candidate)

    if not adjacent_pages:
        return None
    return dominant_doc_id, tuple(adjacent_pages)


# ---------------------------------------------------------------------------
# Private PDF extractor boundary (Docling primary, PyMuPDF + pdfplumber fallback)
# ---------------------------------------------------------------------------


def _table_rows_to_markdown(rows: list[list[str | None]]) -> str:
    cleaned = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in rows if row]
    if not cleaned:
        return ""
    width = max(len(r) for r in cleaned)
    padded = [r + [""] * (width - len(r)) for r in cleaned]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(width)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in padded[1:]]
    return "\n".join([header, sep, *body])


class _DoclingWithFallbackExtractor:
    """Layout-aware PDF extractor: uses Docling by default, optional PyMuPDF+pdfplumber fallback."""

    def __init__(
        self,
        *,
        allow_fallback: bool = False,
        converter_factory: Callable[[], Any] | None = None,
        do_ocr: bool = True,
        batch_size: int | None = None,
    ) -> None:
        self._allow_fallback = allow_fallback
        self._converter_factory = converter_factory
        self._do_ocr = do_ocr
        self._batch_size = batch_size
        self._converter: Any | None = None

    def _get_docling_converter(self) -> Any:
        if self._converter is None:
            try:
                if self._converter_factory is not None:
                    self._converter = self._converter_factory()
                elif self._do_ocr and self._batch_size is None:
                    from docling.document_converter import (  # type: ignore[import-not-found]
                        DocumentConverter,
                    )

                    self._converter = DocumentConverter()
                else:
                    from docling.datamodel.base_models import (  # type: ignore[import-not-found]
                        InputFormat,
                    )
                    from docling.datamodel.pipeline_options import (  # type: ignore[import-not-found]
                        TableFormerMode,
                        ThreadedPdfPipelineOptions,
                    )
                    from docling.document_converter import (  # type: ignore[import-not-found]
                        DocumentConverter,
                        PdfFormatOption,
                    )

                    resolved_batch = max(1, self._batch_size or DEFAULT_PREPARSE_BATCH_SIZE)
                    opts = ThreadedPdfPipelineOptions(
                        do_ocr=self._do_ocr,
                        do_table_structure=True,
                        layout_batch_size=resolved_batch,
                        table_batch_size=resolved_batch,
                        ocr_batch_size=resolved_batch,
                    )
                    opts.table_structure_options.mode = TableFormerMode.ACCURATE
                    self._converter = DocumentConverter(
                        format_options={
                            InputFormat.PDF: PdfFormatOption(pipeline_options=opts)
                        }
                    )
            except ImportError as exc:
                raise ParserUnavailableError(
                    "Docling is not installed. Install it via `uv sync --frozen --extra docling` "
                    "or pass --allow-fallback-parser to use PyMuPDF+pdfplumber."
                ) from exc
        return self._converter

    def _build_docling_stream(self, source: PdfSource) -> Any:
        name = source.source_name or f"{source.doc_id}.pdf"
        raw_stream = io.BytesIO(source.raw_bytes)
        try:
            from docling.datamodel.base_models import (  # type: ignore[import-not-found]
                DocumentStream,
            )
        except ImportError:
            if self._converter_factory is None:
                raise
            return raw_stream
        return DocumentStream(name=name, stream=raw_stream)

    async def extract_pages(self, source: PdfSource) -> list[ExtractedRawPage]:
        try:
            return await asyncio.to_thread(self._extract_with_docling, source)
        except Exception as exc:
            if not self._allow_fallback:
                raise
            logger.warning(
                "Docling failed for %s (%s); falling back to PyMuPDF+pdfplumber",
                source.doc_id,
                exc,
            )
            return await asyncio.to_thread(self._extract_with_pymupdf_pdfplumber, source)

    def _extract_with_docling(self, source: PdfSource) -> list[ExtractedRawPage]:
        converter = self._get_docling_converter()
        stream = self._build_docling_stream(source)
        result = converter.convert(stream)
        doc = result.document
        pages: list[ExtractedRawPage] = []
        for page_no in sorted(doc.pages.keys()):
            md = doc.export_to_markdown(page_no=page_no)
            pages.append(ExtractedRawPage(page_number=int(page_no), markdown=md, parser_used="docling"))
        if not pages:
            raise ValueError("Docling returned zero pages")
        return pages

    def _extract_with_pymupdf_pdfplumber(self, source: PdfSource) -> list[ExtractedRawPage]:
        import pdfplumber
        import pymupdf

        pages: list[ExtractedRawPage] = []
        with pymupdf.open(stream=source.raw_bytes, filetype="pdf") as fitz_doc, pdfplumber.open(
            io.BytesIO(source.raw_bytes)
        ) as plumber_doc:
            for idx in range(len(fitz_doc)):
                text = str(fitz_doc[idx].get_text("text") or "").strip()
                tables_md: list[str] = []
                if idx < len(plumber_doc.pages):
                    for raw_table in plumber_doc.pages[idx].extract_tables() or []:
                        md_table = _table_rows_to_markdown(raw_table)
                        if md_table:
                            tables_md.append(md_table)
                combined = "\n\n".join(part for part in [text, *tables_md] if part)
                pages.append(
                    ExtractedRawPage(
                        page_number=idx + 1,
                        markdown=combined,
                        parser_used="pymupdf_pdfplumber",
                    )
                )
        return pages


def _is_canonical_docling_pages(pages: Sequence[ExtractedRawPage]) -> bool:
    return bool(pages) and all(p.parser_used == "docling" for p in pages)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist a JSON payload to disk via temp file + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.stem}.{os.getpid()}.{uuid4().hex}.tmp"
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


class DiskCachedPdfExtractor:
    """Content-addressed disk cache (`<sha256>.json`) wrapping a `PdfExtractor`.

    Avoids re-running expensive Docling layout/table parsing when iterating on
    chunking, quarantine rules, deduplication, or embedding models.
    """

    def __init__(
        self,
        cache_dir: Path,
        inner: PdfExtractor | None = None,
        *,
        allow_fallback: bool = False,
    ) -> None:
        self._cache_dir = cache_dir
        self._allow_fallback = allow_fallback
        self._inner: PdfExtractor = (
            inner
            if inner is not None
            else _DoclingWithFallbackExtractor(allow_fallback=allow_fallback)
        )

    def _cache_path(self, file_sha256: Sha256Hex) -> Path:
        return self._cache_dir / f"{file_sha256}.json"

    def _load_cached(self, path: Path) -> list[ExtractedRawPage] | None:
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw_pages = payload.get("pages") if isinstance(payload, dict) else None
            if not isinstance(raw_pages, list) or not raw_pages:
                return None
            pages = [
                ExtractedRawPage(
                    page_number=int(item["page_number"]),
                    markdown=str(item["markdown"]),
                    parser_used=str(item["parser_used"]),
                )
                for item in raw_pages
            ]
        except (OSError, KeyError, TypeError, ValueError):
            return None
        if not self._allow_fallback and not _is_canonical_docling_pages(pages):
            return None
        return pages

    def _write_cached(
        self,
        path: Path,
        *,
        doc_id: DocId,
        file_sha256: Sha256Hex,
        pages: Sequence[ExtractedRawPage],
    ) -> None:
        payload = {
            "version": 1,
            "doc_id": str(doc_id),
            "file_sha256": str(file_sha256),
            "pages": [
                {
                    "page_number": p.page_number,
                    "markdown": p.markdown,
                    "parser_used": p.parser_used,
                }
                for p in pages
            ],
        }
        _write_json_atomic(path, payload)

    async def extract_pages(self, source: PdfSource) -> list[ExtractedRawPage]:
        file_sha = compute_sha256(source.raw_bytes)
        cache_path = self._cache_path(file_sha)
        cached = self._load_cached(cache_path)
        if cached is not None:
            return cached
        pages = await self._inner.extract_pages(source)
        if _is_canonical_docling_pages(pages):
            self._write_cached(cache_path, doc_id=source.doc_id, file_sha256=file_sha, pages=pages)
        return pages


_WORKER_DOCLING_EXTRACTOR: _DoclingWithFallbackExtractor | None = None
_WORKER_DOCLING_KEY: tuple[bool, int] | None = None


def _is_sparse_document(pages: Sequence[ExtractedRawPage]) -> bool:
    """Return True when >50% of extracted pages look scanned (<50 non-whitespace chars)."""
    if not pages:
        return False
    sparse = sum(1 for p in pages if len(p.markdown.strip()) < _SPARSE_PAGE_CHAR_THRESHOLD)
    return (sparse / len(pages)) > _SPARSE_DOCUMENT_RATIO_THRESHOLD


def _get_worker_docling_extractor(
    *, do_ocr: bool, batch_size: int
) -> _DoclingWithFallbackExtractor:
    """Reuse one Docling converter per worker; drop the previous mode first to avoid VRAM doubling."""
    global _WORKER_DOCLING_EXTRACTOR, _WORKER_DOCLING_KEY
    key = (do_ocr, batch_size)
    if _WORKER_DOCLING_EXTRACTOR is None or key != _WORKER_DOCLING_KEY:
        _WORKER_DOCLING_EXTRACTOR = None
        _WORKER_DOCLING_EXTRACTOR = _DoclingWithFallbackExtractor(
            allow_fallback=False,
            do_ocr=do_ocr,
            batch_size=batch_size,
        )
        _WORKER_DOCLING_KEY = key
    return _WORKER_DOCLING_EXTRACTOR


def _preparse_single_pdf_pass_worker(
    pdf_path_str: str,
    cache_dir_str: str,
    force: bool,
    do_ocr: bool,
    batch_size: int,
    defer_sparse_to_ocr: bool,
) -> _PreparsePassOutcome:
    """Process-pool worker for one pass of Docling pre-parse (digital fast pass or OCR pass)."""
    pdf_path = Path(pdf_path_str)
    cache_dir = Path(cache_dir_str)
    doc_id = DocId(pdf_path.stem)

    try:
        raw_bytes = pdf_path.read_bytes()
    except OSError as exc:
        return _PreparsePassOutcome(
            result=PreparseDocumentResult(
                doc_id=doc_id,
                source_path=pdf_path_str,
                status="failed",
                error=_format_exception(exc),
            )
        )

    file_sha = compute_sha256(raw_bytes)
    extractor = _get_worker_docling_extractor(do_ocr=do_ocr, batch_size=batch_size)
    cache = DiskCachedPdfExtractor(cache_dir, inner=extractor, allow_fallback=False)
    cache_path = cache._cache_path(file_sha)

    if not force:
        cached = cache._load_cached(cache_path)
        if cached is not None:
            return _PreparsePassOutcome(
                result=PreparseDocumentResult(
                    doc_id=doc_id,
                    source_path=pdf_path_str,
                    status="cached",
                    file_sha256=file_sha,
                    page_count=len(cached),
                )
            )

    source = PdfSource(
        doc_id=doc_id,
        domain=DomainId("preparse"),
        raw_bytes=raw_bytes,
        source_name=pdf_path.name,
    )
    try:
        pages = extractor._extract_with_docling(source)
        if not _is_canonical_docling_pages(pages):
            raise ValueError("Extractor returned non-canonical Docling pages")
        if defer_sparse_to_ocr and not do_ocr and _is_sparse_document(pages):
            return _PreparsePassOutcome(
                result=PreparseDocumentResult(
                    doc_id=doc_id,
                    source_path=pdf_path_str,
                    status="parsed",
                    file_sha256=file_sha,
                    page_count=len(pages),
                ),
                needs_ocr=True,
            )
        cache._write_cached(cache_path, doc_id=doc_id, file_sha256=file_sha, pages=pages)
    except ParserUnavailableError:
        raise
    except Exception as exc:
        return _PreparsePassOutcome(
            result=PreparseDocumentResult(
                doc_id=doc_id,
                source_path=pdf_path_str,
                status="failed",
                file_sha256=file_sha,
                error=_format_exception(exc),
            )
        )

    return _PreparsePassOutcome(
        result=PreparseDocumentResult(
            doc_id=doc_id,
            source_path=pdf_path_str,
            status="parsed",
            file_sha256=file_sha,
            page_count=len(pages),
            ocr_used=do_ocr,
        )
    )


def _preparse_single_pdf_worker(
    pdf_path_str: str,
    cache_dir_str: str,
    force: bool,
) -> PreparseDocumentResult:
    """Process-pool worker that runs Docling synchronously and writes canonical cache JSON."""
    return _preparse_single_pdf_pass_worker(
        pdf_path_str,
        cache_dir_str,
        force,
        True,
        DEFAULT_PREPARSE_BATCH_SIZE,
        False,
    ).result


def _format_preparse_progress(
    *,
    done: int,
    total: int,
    result: PreparseDocumentResult,
    parsed_total: int,
    cached_total: int,
    failed_total: int,
    pages_total: int,
    elapsed_seconds: float,
) -> str:
    if result.status == "failed":
        doc_state = f"failed ({result.error})"
    else:
        ocr_tag = " (OCR)" if result.ocr_used else ""
        doc_state = f"{result.status} pages={result.page_count}{ocr_tag}"
    eta_part = ""
    if total > 0 and done > 0:
        eta_seconds = (elapsed_seconds / done) * max(0, total - done)
        eta_part = f" eta={_format_duration(eta_seconds)}"
    return (
        f"[{done}/{total}] {result.doc_id} {doc_state} | "
        f"totals: parsed={parsed_total} cached={cached_total} "
        f"failed={failed_total} pages={pages_total} | "
        f"elapsed={_format_duration(elapsed_seconds)}{eta_part}"
    )


def _precheck_cached_pdf(
    pdf_path: Path,
    cache_checker: DiskCachedPdfExtractor,
) -> PreparseDocumentResult | None:
    """Return a cached or failed result before spawning workers, or None when parsing is needed."""
    doc_id = DocId(pdf_path.stem)
    try:
        raw_bytes = pdf_path.read_bytes()
    except OSError as exc:
        return PreparseDocumentResult(
            doc_id=doc_id,
            source_path=str(pdf_path),
            status="failed",
            error=_format_exception(exc),
        )
    file_sha = compute_sha256(raw_bytes)
    cached = cache_checker._load_cached(cache_checker._cache_path(file_sha))
    if cached is None:
        return None
    return PreparseDocumentResult(
        doc_id=doc_id,
        source_path=str(pdf_path),
        status="cached",
        file_sha256=file_sha,
        page_count=len(cached),
    )


def _execute_preparse_pending(
    pending: Sequence[tuple[int, Path]],
    *,
    cache_dir: Path,
    workers: int,
    force: bool,
    worker_fn: Callable[[str, str, bool], PreparseDocumentResult],
    record_result: Callable[[int, PreparseDocumentResult], None],
) -> None:
    if not pending:
        return
    if workers <= 1 or len(pending) == 1:
        for idx, pdf_path in pending:
            record_result(idx, worker_fn(str(pdf_path), str(cache_dir), force))
        return

    pool_workers = min(workers, len(pending))
    mp_ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=pool_workers,
        mp_context=mp_ctx,
    ) as executor:
        future_to_idx = {
            executor.submit(worker_fn, str(pdf_path), str(cache_dir), force): idx
            for idx, pdf_path in pending
        }
        try:
            for future in concurrent.futures.as_completed(future_to_idx):
                record_result(future_to_idx[future], future.result())
        except BaseException:
            for fut in future_to_idx:
                fut.cancel()
            raise


def _execute_preparse_pass(
    pending: Sequence[tuple[int, Path]],
    *,
    cache_dir: Path,
    workers: int,
    force: bool,
    do_ocr: bool,
    batch_size: int,
    defer_sparse_to_ocr: bool,
    pass_worker_fn: Callable[[str, str, bool, bool, int, bool], _PreparsePassOutcome],
    record_result: Callable[[int, PreparseDocumentResult], None],
) -> list[tuple[int, Path]]:
    """Run one preparse pass and return `(idx, pdf_path)` pairs deferred to the Pass 2 OCR pool."""
    if not pending:
        return []
    deferred: list[tuple[int, Path]] = []

    def _handle(idx: int, pdf_path: Path, outcome: _PreparsePassOutcome) -> None:
        if outcome.needs_ocr:
            deferred.append((idx, pdf_path))
        else:
            record_result(idx, outcome.result)

    if workers <= 1 or len(pending) == 1:
        for idx, pdf_path in pending:
            outcome = pass_worker_fn(
                str(pdf_path),
                str(cache_dir),
                force,
                do_ocr,
                batch_size,
                defer_sparse_to_ocr,
            )
            _handle(idx, pdf_path, outcome)
        return deferred

    pool_workers = min(workers, len(pending))
    mp_ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=pool_workers,
        mp_context=mp_ctx,
    ) as executor:
        future_to_item = {
            executor.submit(
                pass_worker_fn,
                str(pdf_path),
                str(cache_dir),
                force,
                do_ocr,
                batch_size,
                defer_sparse_to_ocr,
            ): (idx, pdf_path)
            for idx, pdf_path in pending
        }
        try:
            for future in concurrent.futures.as_completed(future_to_item):
                idx, pdf_path = future_to_item[future]
                _handle(idx, pdf_path, future.result())
        except BaseException:
            for fut in future_to_item:
                fut.cancel()
            raise
    return deferred


def preparse_pdfs(
    pdf_paths: Sequence[Path],
    cache_dir: Path,
    *,
    workers: int = 1,
    force: bool = False,
    continue_on_error: bool = True,
    ocr_mode: DoclingOcrMode = DoclingOcrMode.AUTO,
    batch_size: int = DEFAULT_PREPARSE_BATCH_SIZE,
    on_progress: Callable[[str], None] | None = None,
    worker_fn: Callable[[str, str, bool], PreparseDocumentResult] | None = None,
    pass_worker_fn: Callable[[str, str, bool, bool, int, bool], _PreparsePassOutcome]
    | None = None,
) -> PreparseReport:
    """Populate the content-addressed Docling parse cache across parallel workers."""
    resolved_workers = max(1, workers)
    resolved_batch_size = max(1, batch_size)
    cache_dir.mkdir(parents=True, exist_ok=True)
    total = len(pdf_paths)
    results: list[PreparseDocumentResult | None] = [None] * total
    pending: list[tuple[int, Path]] = []

    counts = {"done": 0, "parsed": 0, "cached": 0, "failed": 0, "pages": 0}
    started_at = time.monotonic()

    def _record_result(idx: int, res: PreparseDocumentResult) -> None:
        results[idx] = res
        counts["done"] += 1
        counts[res.status] += 1
        counts["pages"] += res.page_count
        if on_progress is not None:
            on_progress(
                _format_preparse_progress(
                    done=counts["done"],
                    total=total,
                    result=res,
                    parsed_total=counts["parsed"],
                    cached_total=counts["cached"],
                    failed_total=counts["failed"],
                    pages_total=counts["pages"],
                    elapsed_seconds=time.monotonic() - started_at,
                )
            )
        if not continue_on_error and res.status == "failed":
            raise RuntimeError(f"Failed to preparse {res.doc_id}: {res.error}")

    cache_checker = DiskCachedPdfExtractor(cache_dir, allow_fallback=False)
    for idx, pdf_path in enumerate(pdf_paths):
        prechecked = None if force else _precheck_cached_pdf(pdf_path, cache_checker)
        if prechecked is not None:
            _record_result(idx, prechecked)
        else:
            pending.append((idx, pdf_path))

    if worker_fn is not None:
        _execute_preparse_pending(
            pending,
            cache_dir=cache_dir,
            workers=resolved_workers,
            force=force,
            worker_fn=worker_fn,
            record_result=_record_result,
        )
    else:
        resolved_pass_worker = pass_worker_fn or _preparse_single_pdf_pass_worker
        pass1_do_ocr = ocr_mode == DoclingOcrMode.ON
        defer_sparse = ocr_mode == DoclingOcrMode.AUTO
        deferred_ocr = _execute_preparse_pass(
            pending,
            cache_dir=cache_dir,
            workers=resolved_workers,
            force=force,
            do_ocr=pass1_do_ocr,
            batch_size=resolved_batch_size,
            defer_sparse_to_ocr=defer_sparse,
            pass_worker_fn=resolved_pass_worker,
            record_result=_record_result,
        )
        if deferred_ocr:
            if on_progress is not None:
                on_progress(
                    f"Pass 2 OCR: re-parsing {len(deferred_ocr)} scanned document(s) with OCR enabled..."
                )
            _execute_preparse_pass(
                deferred_ocr,
                cache_dir=cache_dir,
                workers=min(resolved_workers, 2),
                force=force,
                do_ocr=True,
                batch_size=resolved_batch_size,
                defer_sparse_to_ocr=False,
                pass_worker_fn=resolved_pass_worker,
                record_result=_record_result,
            )

    return PreparseReport(
        cache_dir=str(cache_dir),
        workers=resolved_workers,
        documents=tuple(r for r in results if r is not None),
        ocr_mode=ocr_mode,
        batch_size=resolved_batch_size,
    )


def _render_pdf_page_png(raw_bytes: bytes, page_number: int, *, dpi: int = 150) -> bytes:
    """Render a 1-indexed PDF page to PNG bytes using PyMuPDF."""
    import pymupdf

    with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
        if page_number < 1 or page_number > len(doc):
            raise ValueError(f"Page {page_number} out of range (1..{len(doc)})")
        pix = doc[page_number - 1].get_pixmap(dpi=dpi)
        return bytes(pix.tobytes("png"))


class DiskCachedVisualDescriber:
    """Content-addressed disk cache (`vlm/<model_slug>/<image_sha256>.json`) for VLM captions."""

    def __init__(self, cache_dir: Path, inner: PageVisualDescriber) -> None:
        self._cache_dir = cache_dir
        self._inner = inner
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", inner.model_id).strip("_") or "default"
        self._vlm_dir = cache_dir / "vlm" / slug

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    def _cache_path(self, image_sha: Sha256Hex) -> Path:
        return self._vlm_dir / f"{image_sha}.json"

    def _load_cached(self, path: Path) -> str | None:
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("description"), str):
                return str(payload["description"])
        except (OSError, TypeError, ValueError):
            return None
        return None

    def _write_cached(self, path: Path, *, image_sha: Sha256Hex, description: str) -> None:
        payload = {
            "version": 1,
            "model_id": self._inner.model_id,
            "image_sha256": str(image_sha),
            "description": description,
        }
        _write_json_atomic(path, payload)

    async def describe_page(
        self,
        *,
        image_png: bytes,
        page_number: int,
    ) -> str:
        image_sha = compute_sha256(image_png)
        cache_path = self._cache_path(image_sha)
        cached = self._load_cached(cache_path)
        if cached is not None:
            return cached
        description = await self._inner.describe_page(
            image_png=image_png,
            page_number=page_number,
        )
        if description.strip():
            self._write_cached(cache_path, image_sha=image_sha, description=description)
        return description


# ---------------------------------------------------------------------------
# Deep Corpus domain owner (PostgreSQL + pgvector + tsvector)
# ---------------------------------------------------------------------------


def _format_vector_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{v:.8f}" for v in vec) + "]"


_DEFAULT_THRESHOLDS = RelevanceThresholds()
_DEFAULT_FILTER = SearchFilter()


class _CompositeSeen:
    """O(1) union membership check over domain SHA counts and in-flight document SHAs."""

    __slots__ = ("_primary", "_secondary")

    def __init__(
        self,
        primary: Container[Sha256Hex],
        secondary: Container[Sha256Hex],
    ) -> None:
        self._primary = primary
        self._secondary = secondary

    def __contains__(self, item: Sha256Hex) -> bool:
        return item in self._primary or item in self._secondary


class _DomainDedupIndex:
    """Per-domain exact-SHA and MinHash LSH index supporting O(pages_in_doc) eviction."""

    __slots__ = ("doc_entries", "lsh", "sha_counts")

    def __init__(self) -> None:
        self.sha_counts: Counter[Sha256Hex] = Counter()
        self.lsh = MinHashLSH(threshold=MINHASH_LSH_THRESHOLD, num_perm=MINHASH_NUM_PERM)
        self.doc_entries: dict[DocId, list[tuple[str, Sha256Hex, bool]]] = {}

    def register(
        self,
        doc_id: DocId,
        staging_key: str,
        content_sha: Sha256Hex,
        minhash_signature: bytes | None,
    ) -> None:
        self.sha_counts[content_sha] += 1
        in_lsh = False
        if minhash_signature:
            if staging_key in self.lsh:
                self.lsh.remove(staging_key)
            self.lsh.insert(staging_key, deserialize_minhash(minhash_signature))
            in_lsh = True
        self.doc_entries.setdefault(doc_id, []).append((staging_key, content_sha, in_lsh))

    def evict_document(self, doc_id: DocId) -> None:
        entries = self.doc_entries.pop(doc_id, None)
        if not entries:
            return
        for staging_key, content_sha, in_lsh in entries:
            remaining = self.sha_counts.get(content_sha, 0) - 1
            if remaining <= 0:
                self.sha_counts.pop(content_sha, None)
            else:
                self.sha_counts[content_sha] = remaining
            if in_lsh and staging_key in self.lsh:
                self.lsh.remove(staging_key)


def _format_duration(seconds: float) -> str:
    total_sec = max(0, int(round(seconds)))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _format_ingest_progress(
    *,
    done: int,
    total: int | None,
    status: DocumentIngestStatus,
    indexed_total: int,
    quarantined_total: int,
    skipped_total: int,
    failed_total: int,
    elapsed_seconds: float,
) -> str:
    counter = f"[{done}/{total}]" if total is not None else f"[{done}]"
    if status.error is not None:
        doc_state = f"failed ({status.error})"
    elif status.skipped_idempotent:
        doc_state = "skipped"
    else:
        doc_state = f"indexed={status.indexed_pages} quarantined={status.quarantined_pages}"
    eta_part = ""
    if total is not None and done > 0:
        eta_seconds = (elapsed_seconds / done) * max(0, total - done)
        eta_part = f" eta={_format_duration(eta_seconds)}"
    return (
        f"{counter} {status.doc_id} {doc_state} | "
        f"totals: indexed={indexed_total} quarantined={quarantined_total} "
        f"skipped={skipped_total} failed={failed_total} | "
        f"elapsed={_format_duration(elapsed_seconds)}{eta_part}"
    )


@dataclass(frozen=True, slots=True)
class _IndexedPageWrite:
    page: CleanedPage
    chunks: tuple[VerifiedChunk, ...]
    vectors: tuple[Sequence[float], ...]


class Corpus:
    """Single owner of doc_staging, document_chunks, ingestion invariants, and hybrid retrieval."""

    def __init__(
        self,
        pool: Any,
        provider: ModelProvider,
        *,
        thresholds: RelevanceThresholds = _DEFAULT_THRESHOLDS,
        profile: ProfileConfig = PROFILES[ProfileName.V3_HARDENED],
        extractor: PdfExtractor | None = None,
        parse_cache_dir: Path | None = None,
        allow_fallback_parser: bool = False,
        visual_describer: PageVisualDescriber | None = None,
        vlm_concurrency: int = 3,
        reranker: ChunkReranker | None = None,
        persist_batch_pages: int = 32,
    ) -> None:
        if provider.dimensions != VECTOR_DIMENSIONS:
            raise ValueError(
                f"Provider embedding dimensions ({provider.dimensions}) != "
                f"schema vector width ({VECTOR_DIMENSIONS})"
            )
        self._pool = pool
        self._provider = provider
        self._thresholds = thresholds
        self._profile = profile
        if extractor is not None:
            self._extractor = extractor
        elif parse_cache_dir is not None:
            self._extractor = DiskCachedPdfExtractor(
                parse_cache_dir, allow_fallback=allow_fallback_parser
            )
        else:
            self._extractor = _DoclingWithFallbackExtractor(allow_fallback=allow_fallback_parser)
        if (
            visual_describer is not None
            and parse_cache_dir is not None
            and not isinstance(visual_describer, DiskCachedVisualDescriber)
        ):
            self._visual_describer: PageVisualDescriber | None = DiskCachedVisualDescriber(
                parse_cache_dir, visual_describer
            )
        else:
            self._visual_describer = visual_describer
        self._vlm_concurrency = max(1, vlm_concurrency)
        self._reranker = reranker
        self._persist_batch_pages = max(1, persist_batch_pages)
        self._dedup_by_domain: dict[DomainId, _DomainDedupIndex] = {}

    @property
    def profile(self) -> ProfileConfig:
        return self._profile

    async def _ensure_domain_dedup_hydrated(self, domain: DomainId) -> _DomainDedupIndex:
        existing = self._dedup_by_domain.get(domain)
        if existing is not None:
            return existing
        index = _DomainDedupIndex()
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT staging_id, doc_id, content_sha256, minhash_signature
                FROM doc_staging
                WHERE profile = %s AND domain = %s AND status = 'INDEXED'
                """,
                (self._profile.name.value, str(domain)),
            )
            rows = await cur.fetchall()
        for staging_id, doc_id_raw, content_sha, mh_blob in rows:
            index.register(
                DocId(str(doc_id_raw)),
                str(staging_id),
                Sha256Hex(content_sha),
                bytes(mh_blob) if mh_blob else None,
            )
        self._dedup_by_domain[domain] = index
        return index

    async def _get_dedup_state(
        self, domain: DomainId
    ) -> tuple[Container[Sha256Hex], set[Sha256Hex], MinHashLSH | None]:
        doc_exact_seen: set[Sha256Hex] = set()
        if not self._profile.enable_dedup:
            return doc_exact_seen, doc_exact_seen, None
        dedup_index = await self._ensure_domain_dedup_hydrated(domain)
        return (
            _CompositeSeen(dedup_index.sha_counts, doc_exact_seen),
            doc_exact_seen,
            dedup_index.lsh,
        )

    async def ensure_ready(self, *, create_vector_index: bool = True) -> None:
        """Apply schema DDL idempotently."""
        ddl = _SCHEMA_PATH.read_text(encoding="utf-8")
        if not create_vector_index:
            ddl = _strip_hnsw_index_ddl(ddl)
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(ddl)
            await conn.commit()

    async def drop_vector_index(self, *, concurrently: bool = False) -> bool:
        """Drop the HNSW vector index if present so bulk ingest avoids per-row maintenance."""
        return await drop_vector_index(self._pool, concurrently=concurrently)

    async def rebuild_vector_index(
        self,
        *,
        maintenance_work_mem: str | None = None,
        concurrently: bool = False,
        force: bool = False,
    ) -> VectorIndexRebuildResult:
        """Build or rebuild the halfvec HNSW vector index on document_chunks."""
        return await rebuild_vector_index(
            self._pool,
            maintenance_work_mem=maintenance_work_mem,
            concurrently=concurrently,
            force=force,
        )

    async def ingest(
        self,
        sources: Iterable[PdfSource | PdfReadFailure],
        *,
        force_reingest: bool = False,
        continue_on_error: bool = False,
        on_progress: Callable[[str], None] | None = None,
        total_documents: int | None = None,
    ) -> IngestReport:
        """Parse, validate, quarantine, deduplicate, table-chunk, embed, and index PDFs."""
        resolved_total = (
            total_documents
            if total_documents is not None
            else (len(sources) if isinstance(sources, Sized) else None)
        )
        statuses: list[DocumentIngestStatus] = []
        indexed_total = 0
        quarantined_total = 0
        skipped_total = 0
        failed_total = 0
        started_at = time.monotonic()

        iterator = iter(sources)
        done = 0
        while True:
            source = await asyncio.to_thread(_next_source, iterator)
            if source is None:
                break
            done += 1
            status = await self._ingest_source_status(
                source,
                force_reingest=force_reingest,
                continue_on_error=continue_on_error,
            )
            statuses.append(status)
            indexed_total += status.indexed_pages
            quarantined_total += status.quarantined_pages
            if status.skipped_idempotent:
                skipped_total += 1
            if status.error is not None:
                failed_total += 1
            if on_progress is not None:
                on_progress(
                    _format_ingest_progress(
                        done=done,
                        total=resolved_total,
                        status=status,
                        indexed_total=indexed_total,
                        quarantined_total=quarantined_total,
                        skipped_total=skipped_total,
                        failed_total=failed_total,
                        elapsed_seconds=time.monotonic() - started_at,
                    )
                )
        return IngestReport(profile=self._profile.name, documents=tuple(statuses))

    async def _ingest_source_status(
        self,
        source: PdfSource | PdfReadFailure,
        *,
        force_reingest: bool,
        continue_on_error: bool,
    ) -> DocumentIngestStatus:
        if isinstance(source, PdfReadFailure):
            if not continue_on_error:
                raise source.cause
            return _failed_document_status(
                source.doc_id,
                error=_format_exception(source.cause),
            )
        try:
            return await self._ingest_single(source, force_reingest=force_reingest)
        except ParserUnavailableError:
            raise
        except _DocumentIngestFailed as failure:
            if not continue_on_error:
                raise failure.cause from None
            return failure.status
        except Exception as exc:
            if not continue_on_error:
                raise
            return _failed_document_status(
                source.doc_id,
                error=_format_exception(exc),
            )

    async def _ingest_single(
        self,
        source: PdfSource,
        *,
        force_reingest: bool,
    ) -> DocumentIngestStatus:
        file_sha = compute_sha256(source.raw_bytes)
        progress = _DocumentIngestProgress(file_sha256=file_sha)
        try:
            return await self._ingest_document(
                source,
                file_sha=file_sha,
                force_reingest=force_reingest,
                progress=progress,
            )
        except ParserUnavailableError:
            raise
        except Exception as exc:
            raise _DocumentIngestFailed(
                exc,
                progress.failed_status(source.doc_id, _format_exception(exc)),
            ) from exc

    async def _ingest_document(
        self,
        source: PdfSource,
        *,
        file_sha: Sha256Hex,
        force_reingest: bool,
        progress: _DocumentIngestProgress,
    ) -> DocumentIngestStatus:
        terminal_pages, needs_staging_reset = await self._read_document_staging(
            source, file_sha=file_sha, force_reingest=force_reingest
        )
        if 0 in terminal_pages and not force_reingest:
            return DocumentIngestStatus(
                doc_id=source.doc_id,
                file_sha256=file_sha,
                skipped_idempotent=True,
                indexed_pages=0,
                quarantined_pages=0,
                chunks_written=0,
                quarantine_breakdown={},
            )

        try:
            raw_pages = await self._extractor.extract_pages(source)
        except ParserUnavailableError:
            raise
        except Exception as exc:
            return await self._record_extraction_failure(
                source,
                file_sha=file_sha,
                exc=exc,
                reset_staging=needs_staging_reset,
            )

        if needs_staging_reset:
            await self._reset_document_staging(source)

        if terminal_pages and len(terminal_pages) >= len(raw_pages) and not force_reingest:
            return DocumentIngestStatus(
                doc_id=source.doc_id,
                file_sha256=file_sha,
                skipped_idempotent=True,
                indexed_pages=0,
                quarantined_pages=0,
                chunks_written=0,
                quarantine_breakdown={},
            )

        raw_pages = await self._enrich_image_pages(
            source, raw_pages, skip_pages=terminal_pages
        )
        parser_counts = dict(Counter(p.parser_used for p in raw_pages))
        progress.parser_breakdown = parser_counts

        quarantined_pages, pending_pages = await self._partition_document_pages(
            source,
            raw_pages,
            file_sha=file_sha,
            terminal_pages=terminal_pages,
        )

        if quarantined_pages:
            await self._persist_quarantines(quarantined_pages)
            progress.quarantine_counts.update(q_page.reason for q_page in quarantined_pages)

        if pending_pages:
            await self._embed_and_persist_pages(pending_pages, progress=progress)

        return DocumentIngestStatus(
            doc_id=source.doc_id,
            file_sha256=file_sha,
            skipped_idempotent=False,
            indexed_pages=progress.indexed_pages,
            quarantined_pages=sum(progress.quarantine_counts.values()),
            chunks_written=progress.chunks_written,
            quarantine_breakdown=dict(progress.quarantine_counts),
            parser_breakdown=parser_counts,
        )

    async def _partition_document_pages(
        self,
        source: PdfSource,
        raw_pages: Sequence[ExtractedRawPage],
        *,
        file_sha: Sha256Hex,
        terminal_pages: set[int],
    ) -> tuple[list[QuarantinedPage], list[tuple[CleanedPage, list[VerifiedChunk]]]]:
        quarantined_pages: list[QuarantinedPage] = []
        pending_pages: list[tuple[CleanedPage, list[VerifiedChunk]]] = []
        exact_seen, doc_exact_seen, domain_lsh = await self._get_dedup_state(source.domain)

        for raw in raw_pages:
            if raw.page_number in terminal_pages:
                continue
            outcome = inspect_page(
                raw,
                source=source,
                file_sha256=file_sha,
                profile=self._profile,
                exact_seen=exact_seen,
                lsh_index=domain_lsh,
            )
            if isinstance(outcome, QuarantinedPage):
                quarantined_pages.append(outcome)
                continue

            chunks = self._chunk_page(outcome)
            if not chunks:
                continue
            if self._profile.enable_dedup:
                doc_exact_seen.add(outcome.content_sha256)
            pending_pages.append((outcome, chunks))

        return quarantined_pages, pending_pages

    async def _embed_and_persist_pages(
        self,
        pending_pages: Sequence[tuple[CleanedPage, list[VerifiedChunk]]],
        *,
        progress: _DocumentIngestProgress,
    ) -> None:
        all_texts = [c.content for _, page_chunks in pending_pages for c in page_chunks]
        all_vectors = await self._provider.embed(all_texts, purpose="document")
        writes: list[_IndexedPageWrite] = []
        offset = 0
        for outcome, page_chunks in pending_pages:
            next_offset = offset + len(page_chunks)
            writes.append(
                _IndexedPageWrite(
                    page=outcome,
                    chunks=tuple(page_chunks),
                    vectors=tuple(all_vectors[offset:next_offset]),
                )
            )
            offset = next_offset

        for start in range(0, len(writes), self._persist_batch_pages):
            batch = writes[start : start + self._persist_batch_pages]
            persisted_ids = await self._persist_indexed_batch(batch)
            progress.indexed_pages += len(batch)
            progress.chunks_written += sum(len(item.chunks) for item in batch)
            for item, persisted_id in zip(batch, persisted_ids, strict=True):
                self._register_dedup(item.page, persisted_id)

    async def _enrich_image_pages(
        self,
        source: PdfSource,
        raw_pages: list[ExtractedRawPage],
        *,
        skip_pages: set[int],
    ) -> list[ExtractedRawPage]:
        if not self._profile.enable_vlm_captioning or self._visual_describer is None:
            return raw_pages

        describer = self._visual_describer
        target_indices = [
            idx
            for idx, raw in enumerate(raw_pages)
            if raw.page_number not in skip_pages and has_image_placeholders(raw.markdown)
        ]
        if not target_indices:
            return raw_pages

        sem = asyncio.Semaphore(self._vlm_concurrency)
        enriched = list(raw_pages)

        async def _describe_one(idx: int) -> None:
            raw = raw_pages[idx]
            async with sem:
                try:
                    png_bytes = await asyncio.to_thread(
                        _render_pdf_page_png, source.raw_bytes, raw.page_number
                    )
                    description = await describer.describe_page(
                        image_png=png_bytes,
                        page_number=raw.page_number,
                    )
                except Exception:
                    return
                merged = merge_visual_description(raw.markdown, description)
                if merged != raw.markdown:
                    enriched[idx] = ExtractedRawPage(
                        page_number=raw.page_number,
                        markdown=merged,
                        parser_used=f"{raw.parser_used}+vlm",
                    )

        await asyncio.gather(*(_describe_one(idx) for idx in target_indices))
        return enriched

    def _chunk_page(self, page: CleanedPage) -> list[VerifiedChunk]:
        if self._profile.preserve_tables:
            return chunk_preserving_tables(
                page,
                max_tokens=self._profile.max_chunk_tokens,
                prose_overlap_tokens=self._profile.prose_overlap_tokens,
            )
        return chunk_naive_fixed(
            page,
            max_tokens=self._profile.max_chunk_tokens,
            overlap_tokens=self._profile.prose_overlap_tokens,
        )

    def _register_dedup(self, page: CleanedPage, staging_id: StagingId) -> None:
        if not self._profile.enable_dedup:
            return
        index = self._dedup_by_domain.get(page.domain)
        if index is None:
            index = _DomainDedupIndex()
            self._dedup_by_domain[page.domain] = index
        index.register(page.doc_id, str(staging_id), page.content_sha256, page.minhash_signature)

    async def _record_extraction_failure(
        self,
        source: PdfSource,
        *,
        file_sha: Sha256Hex,
        exc: Exception,
        reset_staging: bool,
    ) -> DocumentIngestStatus:
        if reset_staging:
            await self._reset_document_staging(source)
        q_page = _make_quarantined(
            staging_id=StagingId(uuid4()),
            source=source,
            page_number=0,
            file_sha256=file_sha,
            content_sha256=file_sha,
            reason=QuarantineReason.UNPARSEABLE_CONTAINER,
            detail=f"PDF container parse failed: {exc}",
        )
        await self._persist_quarantines([q_page])
        return DocumentIngestStatus(
            doc_id=source.doc_id,
            file_sha256=file_sha,
            skipped_idempotent=False,
            indexed_pages=0,
            quarantined_pages=1,
            chunks_written=0,
            quarantine_breakdown={QuarantineReason.UNPARSEABLE_CONTAINER: 1},
        )

    async def _read_document_staging(
        self,
        source: PdfSource,
        *,
        file_sha: Sha256Hex,
        force_reingest: bool,
    ) -> tuple[set[int], bool]:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT page_number, file_sha256, status
                FROM doc_staging
                WHERE profile = %s AND domain = %s AND doc_id = %s
                """,
                (self._profile.name.value, str(source.domain), str(source.doc_id)),
            )
            rows = await cur.fetchall()
            if not rows:
                return set(), False

            existing_shas = {row[1] for row in rows}
            if force_reingest or existing_shas != {str(file_sha)}:
                return set(), True

            return (
                {int(row[0]) for row in rows if row[2] in ("INDEXED", "QUARANTINED")},
                False,
            )

    async def _reset_document_staging(self, source: PdfSource) -> None:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM doc_staging WHERE profile = %s AND domain = %s AND doc_id = %s",
                (self._profile.name.value, str(source.domain), str(source.doc_id)),
            )
            await conn.commit()
        dedup_index = self._dedup_by_domain.get(source.domain)
        if dedup_index is not None:
            dedup_index.evict_document(source.doc_id)

    async def _persist_quarantines(self, pages: Sequence[QuarantinedPage]) -> None:
        if not pages:
            return
        params_seq = [
            (
                page.staging_id,
                str(page.doc_id),
                page.page_number,
                str(page.domain),
                self._profile.name.value,
                str(page.file_sha256),
                str(page.content_sha256),
                page.reason.value,
                page.detail,
            )
            for page in pages
        ]
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.executemany(
                """
                INSERT INTO doc_staging (
                    staging_id, doc_id, page_number, domain, profile,
                    file_sha256, content_sha256, status,
                    quarantine_reason, quarantine_detail, cleaned_markdown, minhash_signature
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'QUARANTINED', %s, %s, NULL, NULL)
                ON CONFLICT (profile, domain, doc_id, page_number) DO UPDATE SET
                    file_sha256 = EXCLUDED.file_sha256,
                    content_sha256 = EXCLUDED.content_sha256,
                    status = 'QUARANTINED',
                    quarantine_reason = EXCLUDED.quarantine_reason,
                    quarantine_detail = EXCLUDED.quarantine_detail,
                    cleaned_markdown = NULL,
                    minhash_signature = NULL,
                    updated_at = now()
                """,
                params_seq,
            )
            await conn.commit()

    async def _persist_indexed_batch(
        self,
        batch: Sequence[_IndexedPageWrite],
    ) -> list[StagingId]:
        if not batch:
            return []
        domain = batch[0].page.domain
        if any(item.page.domain != domain for item in batch):
            raise ValueError("All pages in an indexed persistence batch must share one domain")

        staging_params = [
            (
                item.page.staging_id,
                str(item.page.doc_id),
                item.page.page_number,
                str(item.page.domain),
                self._profile.name.value,
                str(item.page.file_sha256),
                str(item.page.content_sha256),
                item.page.markdown,
                item.page.minhash_signature,
            )
            for item in batch
        ]

        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.executemany(
                """
                INSERT INTO doc_staging (
                    staging_id, doc_id, page_number, domain, profile,
                    file_sha256, content_sha256, status,
                    quarantine_reason, quarantine_detail, cleaned_markdown, minhash_signature
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'INDEXED', NULL, NULL, %s, %s)
                ON CONFLICT (profile, domain, doc_id, page_number) DO UPDATE SET
                    file_sha256 = EXCLUDED.file_sha256,
                    content_sha256 = EXCLUDED.content_sha256,
                    status = 'INDEXED',
                    quarantine_reason = NULL,
                    quarantine_detail = NULL,
                    cleaned_markdown = EXCLUDED.cleaned_markdown,
                    minhash_signature = EXCLUDED.minhash_signature,
                    updated_at = now()
                RETURNING staging_id
                """,
                staging_params,
                returning=True,
            )
            persisted_ids: list[StagingId] = []
            while True:
                row = await cur.fetchone()
                if row is not None:
                    persisted_ids.append(StagingId(row[0]))
                if not cur.nextset():
                    break
            if len(persisted_ids) != len(batch):
                raise RuntimeError(
                    f"Expected {len(batch)} staging_id rows from batch upsert, "
                    f"got {len(persisted_ids)}"
                )

            await cur.execute(
                """
                DELETE FROM document_chunks
                WHERE profile = %s AND domain = %s AND staging_id = ANY(%s)
                """,
                (self._profile.name.value, str(domain), persisted_ids),
            )

            chunk_params = [
                (
                    chunk.chunk_id,
                    persisted_id,
                    str(chunk.doc_id),
                    chunk.page_number,
                    chunk.chunk_index,
                    str(chunk.domain),
                    self._profile.name.value,
                    chunk.has_table,
                    chunk.content,
                    _format_vector_literal(vec),
                )
                for item, persisted_id in zip(batch, persisted_ids, strict=True)
                for chunk, vec in zip(item.chunks, item.vectors, strict=True)
            ]
            if chunk_params:
                await cur.executemany(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, staging_id, doc_id, page_number, chunk_index,
                        domain, profile, has_table, content, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                    """,
                    chunk_params,
                )
            await conn.commit()
            return persisted_ids

    async def retrieve(
        self,
        query: str,
        *,
        filters: SearchFilter = _DEFAULT_FILTER,
        top_k: int | None = None,
    ) -> RetrievalDecision:
        """Run hybrid (or dense-only for V1) retrieval, refusal gating, and optional reranking."""
        limit = top_k or self._profile.top_k
        candidate_k = max(limit * 4, 24)
        should_rerank = self._profile.enable_reranker and self._reranker is not None
        sql_limit = candidate_k * 2 if should_rerank else limit
        embeddings = await self._provider.embed([query], purpose="query")
        vec_literal = _format_vector_literal(embeddings[0])

        if self._profile.use_hybrid_rrf:
            lexical_query = build_lexical_tsquery(query)
            sql, params = build_hybrid_retrieval_sql(
                profile=self._profile.name,
                filters=filters,
                vec_literal=vec_literal,
                lexical_query=lexical_query,
                candidate_k=candidate_k,
                rrf_k=self._profile.rrf_k,
                sql_limit=sql_limit,
            )
        else:
            sql, params = build_dense_retrieval_sql(
                profile=self._profile.name,
                filters=filters,
                vec_literal=vec_literal,
                sql_limit=sql_limit,
            )

        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(_HNSW_ITERATIVE_SCAN_SQL)
            await cur.execute(sql, params)
            rows = await cur.fetchall()

        chunks = [
            ScoredChunk(
                chunk_id=ChunkId(row[0]),
                doc_id=DocId(row[1]),
                page_number=int(row[2]),
                domain=DomainId(row[3]),
                has_table=bool(row[4]),
                content=str(row[5]),
                dense_similarity=float(row[6]),
                bm25_score=float(row[7]),
                dense_rank=int(row[8]) if row[8] is not None else None,
                lexical_rank=int(row[9]) if row[9] is not None else None,
                rrf_score=float(row[10]),
            )
            for row in rows
        ]
        decision = evaluate_refusal_gate(
            query,
            chunks,
            self._thresholds,
            enforce_gate=self._profile.enforce_refusal_gate,
        )
        if isinstance(decision, RefusedRetrieval):
            return decision
        candidate_pool = decision.chunks
        if should_rerank:
            reranked_decision = await self._rerank_evidence(decision, limit=limit)
            if isinstance(reranked_decision, RefusedRetrieval):
                return reranked_decision
            decision = reranked_decision
        return await self._expand_adjacent_pages(
            decision,
            candidate_pool=candidate_pool,
            filters=filters,
        )

    async def _rerank_evidence(
        self,
        decision: GroundedEvidence,
        *,
        limit: int,
    ) -> RetrievalDecision:
        assert self._reranker is not None
        try:
            results = await self._reranker.rerank(
                decision.query,
                [c.content for c in decision.chunks],
                top_n=limit,
            )
        except Exception:
            results = []

        seen: set[int] = set()
        reranked: list[ScoredChunk] = []
        for res in results:
            if 0 <= res.index < len(decision.chunks) and res.index not in seen:
                seen.add(res.index)
                reranked.append(
                    replace(decision.chunks[res.index], rerank_score=res.relevance_score)
                )

        final_chunks = tuple(reranked[:limit]) if reranked else decision.chunks[:limit]
        return evaluate_post_rerank_gate(
            decision,
            final_chunks,
            enforce_gate=self._profile.enforce_refusal_gate,
        )

    async def _fetch_adjacent_page_chunks(
        self,
        dominant_doc_id: DocId,
        missing_pages: list[int],
        page_rank: dict[int, int],
        seen_ids: set[ChunkId],
        *,
        filters: SearchFilter,
    ) -> list[ScoredChunk]:
        domain_val = str(filters.domain) if filters.domain is not None else None
        try:
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    _ADJACENT_PAGES_SQL,
                    (
                        self._profile.name.value,
                        str(dominant_doc_id),
                        missing_pages,
                        domain_val,
                        domain_val,
                        filters.has_table,
                        filters.has_table,
                    ),
                )
                rows = await cur.fetchall()
        except Exception:
            return []

        fetched: list[tuple[int, int, ScoredChunk]] = []
        for row_idx, row in enumerate(rows):
            chunk_id = ChunkId(row[0])
            doc_id = DocId(row[1])
            page_number = int(row[2])
            if doc_id != dominant_doc_id or page_number not in page_rank or chunk_id in seen_ids:
                continue
            fetched.append(
                (
                    page_rank[page_number],
                    row_idx,
                    ScoredChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        page_number=page_number,
                        domain=DomainId(row[3]),
                        has_table=bool(row[4]),
                        content=str(row[5]),
                        dense_similarity=0.0,
                        bm25_score=0.0,
                        rrf_score=0.0,
                    ),
                )
            )
        fetched.sort(key=lambda item: (item[0], item[1]))
        return [chunk for _, _, chunk in fetched]

    async def _expand_adjacent_pages(
        self,
        decision: GroundedEvidence,
        *,
        candidate_pool: Sequence[ScoredChunk],
        filters: SearchFilter,
    ) -> GroundedEvidence:
        if (
            not self._profile.enable_adjacent_page_expansion
            or self._profile.max_adjacent_chunks <= 0
        ):
            return decision

        target = select_adjacent_page_targets(decision.chunks)
        if target is None:
            return decision

        dominant_doc_id, adjacent_pages = target
        page_rank = {page: idx for idx, page in enumerate(adjacent_pages)}
        max_added = self._profile.max_adjacent_chunks
        seen_ids: set[ChunkId] = {chunk.chunk_id for chunk in decision.chunks}
        added: list[ScoredChunk] = []
        covered_pages: set[int] = set()

        pool_matches = sorted(
            (
                chunk
                for chunk in candidate_pool
                if chunk.doc_id == dominant_doc_id
                and chunk.page_number in page_rank
                and chunk.chunk_id not in seen_ids
            ),
            key=lambda c: (page_rank[c.page_number], -c.rrf_score),
        )
        for chunk in pool_matches:
            if len(added) >= max_added:
                break
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                added.append(chunk)
                covered_pages.add(chunk.page_number)

        missing_pages = [page for page in adjacent_pages if page not in covered_pages]
        if missing_pages and len(added) < max_added:
            db_chunks = await self._fetch_adjacent_page_chunks(
                dominant_doc_id,
                missing_pages,
                page_rank,
                seen_ids,
                filters=filters,
            )
            for chunk in db_chunks:
                if len(added) >= max_added:
                    break
                if chunk.chunk_id not in seen_ids:
                    seen_ids.add(chunk.chunk_id)
                    added.append(chunk)

        if not added:
            return decision

        return GroundedEvidence(
            query=decision.query,
            chunks=decision.chunks + tuple(added),
            max_dense_similarity=decision.max_dense_similarity,
            max_bm25_score=decision.max_bm25_score,
            top_rrf_score=decision.top_rrf_score,
            thresholds=decision.thresholds,
            gate_bypassed=decision.gate_bypassed,
        )

    async def quarantine_report(
        self,
        *,
        domain: DomainId | None = None,
        limit: int = 50,
    ) -> CorpusStatusSummary:
        """Inspect current indexed vs quarantined counts and recent quarantine reasons."""
        domain_val = str(domain) if domain is not None else None
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE status = 'INDEXED'),
                    COUNT(*) FILTER (WHERE status = 'QUARANTINED')
                FROM doc_staging
                WHERE profile = %s AND (%s::text IS NULL OR domain = %s)
                """,
                (self._profile.name.value, domain_val, domain_val),
            )
            indexed_pages, quarantined_pages = await cur.fetchone()

            await cur.execute(
                """
                SELECT COUNT(*), COUNT(*) FILTER (WHERE has_table)
                FROM document_chunks
                WHERE profile = %s AND (%s::text IS NULL OR domain = %s)
                """,
                (self._profile.name.value, domain_val, domain_val),
            )
            total_chunks, table_chunks = await cur.fetchone()

            await cur.execute(
                """
                SELECT staging_id, doc_id, page_number, domain, quarantine_reason, quarantine_detail, created_at
                FROM doc_staging
                WHERE profile = %s AND status = 'QUARANTINED'
                  AND (%s::text IS NULL OR domain = %s)
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (self._profile.name.value, domain_val, domain_val, limit),
            )
            records = tuple(
                QuarantineRecord(
                    staging_id=StagingId(r[0]),
                    doc_id=DocId(r[1]),
                    page_number=int(r[2]),
                    domain=DomainId(r[3]),
                    reason=QuarantineReason(r[4]),
                    detail=str(r[5] or ""),
                    created_at=r[6],
                )
                for r in await cur.fetchall()
            )

        return CorpusStatusSummary(
            profile=self._profile.name,
            indexed_pages=int(indexed_pages or 0),
            quarantined_pages=int(quarantined_pages or 0),
            total_chunks=int(total_chunks or 0),
            table_chunks=int(table_chunks or 0),
            recent_quarantines=records,
        )

    async def list_domains(self) -> tuple[DomainId, ...]:
        """Return sorted distinct indexed domains for the active corpus profile."""
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT DISTINCT domain
                FROM document_chunks
                WHERE profile = %s
                ORDER BY domain ASC
                """,
                (self._profile.name.value,),
            )
            rows = await cur.fetchall()
        return tuple(DomainId(str(row[0])) for row in rows if row and str(row[0]).strip())


async def drop_vector_index(pool: Any, *, concurrently: bool = False) -> bool:
    """Drop the HNSW vector index if present in the active schema.

    Returns True if the index existed and was dropped, False otherwise.
    """
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(_INDEX_STATUS_SQL, (HNSW_VECTOR_INDEX_NAME,))
            row = await cur.fetchone()
        if row is None:
            await conn.rollback()
            return False

        if concurrently:
            # psycopg3 requires idle transaction state before toggling autocommit.
            await conn.rollback()
            await conn.set_autocommit(True)
            try:
                async with conn.cursor() as cur:
                    await cur.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {HNSW_VECTOR_INDEX_NAME}")
            finally:
                if not getattr(conn, "closed", False):
                    await conn.set_autocommit(False)
        else:
            async with conn.cursor() as cur:
                await cur.execute(f"DROP INDEX IF EXISTS {HNSW_VECTOR_INDEX_NAME}")
            await conn.commit()
    return True


async def rebuild_vector_index(
    pool: Any,
    *,
    maintenance_work_mem: str | None = None,
    concurrently: bool = False,
    force: bool = False,
) -> VectorIndexRebuildResult:
    """Build or rebuild the halfvec HNSW vector index on document_chunks.

    Converges cleanly if a prior CONCURRENTLY build left an invalid index behind.
    """
    started_at = time.monotonic()
    validated_mem = (
        validate_maintenance_work_mem(maintenance_work_mem)
        if maintenance_work_mem is not None
        else None
    )

    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(_INDEX_STATUS_SQL, (HNSW_VECTOR_INDEX_NAME,))
            row = await cur.fetchone()

        exists = row is not None
        is_valid = bool(row[0]) if row is not None else False
        if exists and is_valid and not force:
            await conn.rollback()
            return VectorIndexRebuildResult(
                index_name=HNSW_VECTOR_INDEX_NAME,
                status="already_valid",
                concurrently=concurrently,
                maintenance_work_mem=validated_mem,
                elapsed_seconds=round(time.monotonic() - started_at, 3),
            )

        concurrently_clause = "CONCURRENTLY " if concurrently else ""
        create_sql = (
            f"CREATE INDEX {concurrently_clause}IF NOT EXISTS {HNSW_VECTOR_INDEX_NAME} "
            f"ON document_chunks USING hnsw ((embedding::halfvec({VECTOR_DIMENSIONS})) halfvec_cosine_ops) "
            "WITH (m = 16, ef_construction = 64)"
        )

        if concurrently:
            # psycopg3 requires idle transaction state before toggling autocommit.
            await conn.rollback()
            await conn.set_autocommit(True)
            try:
                async with conn.cursor() as cur:
                    if exists:
                        await cur.execute(
                            f"DROP INDEX CONCURRENTLY IF EXISTS {HNSW_VECTOR_INDEX_NAME}"
                        )
                    if validated_mem is not None:
                        await cur.execute(
                            "SELECT set_config('maintenance_work_mem', %s, false)",
                            (validated_mem,),
                        )
                    await cur.execute(create_sql)
            finally:
                if validated_mem is not None and not getattr(conn, "closed", False):
                    try:
                        async with conn.cursor() as cur:
                            await cur.execute("RESET maintenance_work_mem")
                    except Exception:
                        await conn.close()
                if not getattr(conn, "closed", False):
                    await conn.set_autocommit(False)
        else:
            async with conn.cursor() as cur:
                if exists:
                    await cur.execute(f"DROP INDEX IF EXISTS {HNSW_VECTOR_INDEX_NAME}")
                if validated_mem is not None:
                    await cur.execute(
                        "SELECT set_config('maintenance_work_mem', %s, true)",
                        (validated_mem,),
                    )
                await cur.execute(create_sql)
            await conn.commit()

    return VectorIndexRebuildResult(
        index_name=HNSW_VECTOR_INDEX_NAME,
        status="rebuilt",
        concurrently=concurrently,
        maintenance_work_mem=validated_mem,
        elapsed_seconds=round(time.monotonic() - started_at, 3),
    )
