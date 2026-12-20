"""PostgreSQL 16 + pgvector + tsvector integration invariants.

Requires a live PostgreSQL 16 database with the ``vector`` extension reachable
at ``DATABASE_URL`` (or the default local Docker Compose URL).
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Sequence
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from psycopg_pool import AsyncConnectionPool

from hardened_doc_rag.corpus import (
    HNSW_VECTOR_INDEX_NAME,
    Corpus,
    ExtractedRawPage,
    drop_vector_index,
    rebuild_vector_index,
)
from hardened_doc_rag.query_engine import QueryEngine
from hardened_doc_rag.types import (
    PROFILES,
    VECTOR_DIMENSIONS,
    AnsweredOutcome,
    ChatMessage,
    DocId,
    DomainId,
    EmbedPurpose,
    GenerationOptions,
    GroundedEvidence,
    ModelCompletionDone,
    ModelStreamChunk,
    ModelTextDelta,
    PdfSource,
    ProfileName,
    QuarantineReason,
    QueryRequest,
    RefusedOutcome,
    RefusedRetrieval,
    SearchFilter,
    Vector,
)

pytestmark = pytest.mark.integration

DEFAULT_DATABASE_URL = "postgresql://rag:rag_dev_password@localhost:5432/hardened_doc_rag"


class _DeterministicProvider:
    """Offline ModelProvider stub isolating only external OpenAI/OpenRouter calls."""

    def __init__(self) -> None:
        self.stream_calls = 0

    @property
    def dimensions(self) -> int:
        return VECTOR_DIMENSIONS

    async def embed(self, texts: Sequence[str], *, purpose: EmbedPurpose) -> list[Vector]:
        _ = purpose
        vectors: list[Vector] = []
        for text in texts:
            lower = text.lower()
            if "cloud" in lower or "operating margin" in lower or "segment" in lower:
                vec = [0.0] * VECTOR_DIMENSIONS
                vec[0] = 0.98
                vec[1] = 0.19
            else:
                vec = [0.0] * VECTOR_DIMENSIONS
                vec[2] = 1.0
            vectors.append(tuple(vec))
        return vectors

    async def stream_structured(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any],
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[ModelStreamChunk]:
        _ = (messages, json_schema, options)
        self.stream_calls += 1
        payload = (
            '{"answer": "Cloud segment operating margin was 31.4% in FY2024.", '
            '"citations": [{"doc_id": "integ_10k", "page_number": 1, "quote": "Cloud | 31.4%"}], '
            '"confidence_note": null}'
        )
        yield ModelTextDelta(delta=payload)
        yield ModelCompletionDone(raw_json=payload, input_tokens=50, output_tokens=25)


class _StaticExtractor:
    def __init__(self, pages_by_doc: dict[str, list[ExtractedRawPage]]) -> None:
        self._pages = pages_by_doc

    async def extract_pages(self, source: PdfSource) -> list[ExtractedRawPage]:
        return self._pages[str(source.doc_id)]


@pytest.fixture
async def pg_pool() -> AsyncIterator[AsyncConnectionPool[Any]]:
    database_url = os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
    async with AsyncConnectionPool(conninfo=database_url, open=False) as pool:
        await pool.open()
        try:
            yield pool
        finally:
            async with pool.connection() as conn, conn.cursor() as cur:
                try:
                    await cur.execute(
                        "DELETE FROM doc_staging WHERE doc_id LIKE 'integ\\_%' ESCAPE '\\'"
                    )
                    await conn.commit()
                except psycopg.errors.UndefinedTable:
                    await conn.rollback()


async def test_quarantine_composite_fk_blocks_raw_sql_chunk_insert(
    pg_pool: AsyncConnectionPool[Any],
) -> None:
    """Raw SQL insert into document_chunks for a QUARANTINED staging row fails with 23503."""
    provider = _DeterministicProvider()
    pages = {
        "integ_bad": [
            ExtractedRawPage(page_number=1, markdown="   ", parser_used="docling"),
            ExtractedRawPage(
                page_number=2,
                markdown="Corrupted " + ("\ufffd" * 20) + " financial text.",
                parser_used="docling",
            ),
        ]
    }
    corpus = Corpus(
        pg_pool,
        provider,
        profile=PROFILES[ProfileName.V3_HARDENED],
        extractor=_StaticExtractor(pages),
    )
    await corpus.ensure_ready()
    source = PdfSource(doc_id=DocId("integ_bad"), domain=DomainId("finance"), raw_bytes=b"%PDF-bad")
    report = await corpus.ingest([source], force_reingest=True)

    assert report.total_quarantined_pages == 2
    assert report.total_indexed_pages == 0

    fk_sqlstate: str | None = None
    async with pg_pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT staging_id FROM doc_staging WHERE doc_id = 'integ_bad' AND status = 'QUARANTINED' LIMIT 1"
        )
        row = await cur.fetchone()
        assert row is not None
        quarantined_id = row[0]
        zero_vec = "[" + ",".join(["0"] * VECTOR_DIMENSIONS) + "]"
        try:
            await cur.execute(
                """
                INSERT INTO document_chunks (
                    chunk_id, staging_id, doc_id, page_number, chunk_index,
                    domain, profile, has_table, content, embedding
                ) VALUES (%s, %s, 'integ_bad', 1, 0, 'finance', 'v3_hardened', false, 'illegal', %s::vector)
                """,
                (uuid4(), quarantined_id, zero_vec),
            )
            await conn.commit()
        except psycopg.errors.ForeignKeyViolation as exc:
            fk_sqlstate = exc.sqlstate
            await conn.rollback()

    assert fk_sqlstate == "23503"


async def test_hybrid_rrf_retrieval_and_ood_refusal_gate(
    pg_pool: AsyncConnectionPool[Any],
) -> None:
    """In-domain query returns AnsweredOutcome; out-of-domain query short-circuits with 0 LLM calls."""
    provider = _DeterministicProvider()
    table_md = (
        "## Segment Margin\n\n"
        "Operating margin across primary reporting segments for FY2024:\n\n"
        "| Segment | Operating Margin |\n"
        "| --- | --- |\n"
        "| Cloud | 31.4% |\n"
        "| Enterprise | 22.1% |"
    )
    corpus = Corpus(
        pg_pool,
        provider,
        profile=PROFILES[ProfileName.V3_HARDENED],
        extractor=_StaticExtractor(
            {"integ_10k": [ExtractedRawPage(page_number=1, markdown=table_md, parser_used="docling")]}
        ),
    )
    await corpus.ensure_ready()
    source = PdfSource(doc_id=DocId("integ_10k"), domain=DomainId("finance"), raw_bytes=b"%PDF-10k-v1")
    await corpus.ingest([source], force_reingest=True)

    engine = QueryEngine(corpus, provider)
    in_domain = await engine.ask(
        QueryRequest(
            query="What was Cloud operating margin?",
            filters=SearchFilter(domain=DomainId("finance"), doc_id=DocId("integ_10k")),
        )
    ).collect()
    calls_after_in_domain = provider.stream_calls

    out_of_domain = await engine.ask(
        QueryRequest(
            query="How do I bake sourdough bread?",
            filters=SearchFilter(domain=DomainId("finance"), doc_id=DocId("integ_10k")),
        )
    ).collect()
    calls_after_ood = provider.stream_calls

    assert isinstance(in_domain, AnsweredOutcome)
    assert in_domain.answer.citations[0].page_number == 1
    assert isinstance(out_of_domain, RefusedOutcome)
    assert calls_after_ood == calls_after_in_domain


async def test_idempotent_reingest_revision_cascade_and_cross_doc_duplicate(
    pg_pool: AsyncConnectionPool[Any],
) -> None:
    """Identical re-ingest skips, revised bytes re-index cleanly, new doc_id duplicate quarantines."""
    provider = _DeterministicProvider()
    page_md = (
        "Consolidated statements of cash flows for fiscal year 2024 show strong operating cash generation "
        "driven by enterprise cloud subscriptions and disciplined capital allocation."
    )
    pages = {
        "integ_idem": [ExtractedRawPage(page_number=1, markdown=page_md, parser_used="docling")],
        "integ_idem_copy": [ExtractedRawPage(page_number=1, markdown=page_md, parser_used="docling")],
    }
    corpus = Corpus(
        pg_pool,
        provider,
        profile=PROFILES[ProfileName.V3_HARDENED],
        extractor=_StaticExtractor(pages),
    )
    await corpus.ensure_ready()

    src_v1 = PdfSource(doc_id=DocId("integ_idem"), domain=DomainId("finance"), raw_bytes=b"%PDF-idem-v1")
    first = await corpus.ingest([src_v1], force_reingest=True)
    second = await corpus.ingest([src_v1])

    src_v2 = PdfSource(doc_id=DocId("integ_idem"), domain=DomainId("finance"), raw_bytes=b"%PDF-idem-v2")
    revised = await corpus.ingest([src_v2])

    src_copy = PdfSource(
        doc_id=DocId("integ_idem_copy"),
        domain=DomainId("finance"),
        raw_bytes=b"%PDF-idem-v2",
    )
    dup_copy = await corpus.ingest([src_copy], force_reingest=True)

    assert first.documents[0].indexed_pages == 1
    assert second.documents[0].skipped_idempotent is True
    assert revised.documents[0].indexed_pages == 1
    assert revised.documents[0].quarantined_pages == 0
    assert dup_copy.documents[0].quarantined_pages == 1
    assert dup_copy.documents[0].quarantine_breakdown == {QuarantineReason.EXACT_DUPLICATE: 1}

    async with pg_pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT COUNT(*) FROM document_chunks WHERE doc_id = 'integ_idem'")
        row = await cur.fetchone()
        assert row is not None and row[0] == 1


async def test_same_doc_id_and_identical_bytes_ingest_independently_across_domains(
    pg_pool: AsyncConnectionPool[Any],
) -> None:
    """Identical doc_id and bytes ingest independently across domains while dedup holds within a domain."""
    provider = _DeterministicProvider()
    shared_md = (
        "## Segment Margin\n\n"
        "Operating margin across primary reporting segments for FY2024:\n\n"
        "| Segment | Operating Margin |\n"
        "| --- | --- |\n"
        "| Cloud | 31.4% |\n"
        "| Enterprise | 22.1% |"
    )
    pages = {
        "integ_shared_doc": [ExtractedRawPage(page_number=1, markdown=shared_md, parser_used="docling")],
        "integ_shared_doc_copy": [ExtractedRawPage(page_number=1, markdown=shared_md, parser_used="docling")],
    }
    corpus = Corpus(
        pg_pool,
        provider,
        profile=PROFILES[ProfileName.V3_HARDENED],
        extractor=_StaticExtractor(pages),
    )
    await corpus.ensure_ready()

    shared_bytes = b"%PDF-shared-cross-domain-v1"
    finance_src = PdfSource(
        doc_id=DocId("integ_shared_doc"),
        domain=DomainId("finance"),
        raw_bytes=shared_bytes,
    )
    energy_src = PdfSource(
        doc_id=DocId("integ_shared_doc"),
        domain=DomainId("energy"),
        raw_bytes=shared_bytes,
    )

    fin_report = await corpus.ingest([finance_src], force_reingest=True)
    energy_report = await corpus.ingest([energy_src])

    assert fin_report.documents[0].skipped_idempotent is False
    assert fin_report.documents[0].indexed_pages == 1
    assert fin_report.documents[0].quarantined_pages == 0
    assert energy_report.documents[0].skipped_idempotent is False
    assert energy_report.documents[0].indexed_pages == 1
    assert energy_report.documents[0].quarantined_pages == 0

    reingest_energy = await corpus.ingest([energy_src], force_reingest=True)
    assert reingest_energy.documents[0].skipped_idempotent is False
    assert reingest_energy.documents[0].indexed_pages == 1
    assert reingest_energy.documents[0].quarantined_pages == 0

    async with pg_pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT domain, COUNT(*)
            FROM doc_staging
            WHERE profile = %s AND doc_id = 'integ_shared_doc' AND status = 'INDEXED'
            GROUP BY domain
            """,
            (ProfileName.V3_HARDENED.value,),
        )
        staging_counts = {str(r[0]): int(r[1]) for r in await cur.fetchall()}
        await cur.execute(
            """
            SELECT domain, COUNT(*)
            FROM document_chunks
            WHERE profile = %s AND doc_id = 'integ_shared_doc'
            GROUP BY domain
            """,
            (ProfileName.V3_HARDENED.value,),
        )
        chunk_counts = {str(r[0]): int(r[1]) for r in await cur.fetchall()}

    assert staging_counts == {"finance": 1, "energy": 1}
    assert chunk_counts == {"finance": 1, "energy": 1}

    fin_decision = await corpus.retrieve(
        "What was Cloud operating margin?",
        filters=SearchFilter(domain=DomainId("finance"), doc_id=DocId("integ_shared_doc")),
    )
    energy_decision = await corpus.retrieve(
        "What was Cloud operating margin?",
        filters=SearchFilter(domain=DomainId("energy"), doc_id=DocId("integ_shared_doc")),
    )
    assert isinstance(fin_decision, GroundedEvidence)
    assert isinstance(energy_decision, GroundedEvidence)
    assert {c.domain for c in fin_decision.chunks} == {DomainId("finance")}
    assert {c.domain for c in energy_decision.chunks} == {DomainId("energy")}

    energy_copy_src = PdfSource(
        doc_id=DocId("integ_shared_doc_copy"),
        domain=DomainId("energy"),
        raw_bytes=shared_bytes,
    )
    dup_report = await corpus.ingest([energy_copy_src], force_reingest=True)
    assert dup_report.documents[0].indexed_pages == 0
    assert dup_report.documents[0].quarantined_pages == 1
    assert dup_report.documents[0].quarantine_breakdown == {QuarantineReason.EXACT_DUPLICATE: 1}


async def test_halfvec_hnsw_index_and_dynamic_filtered_retrieval_paths(
    pg_pool: AsyncConnectionPool[Any],
) -> None:
    """Schema ensures a halfvec(1536) HNSW index and supports dense, hybrid, table, and empty-lexical queries."""
    provider = _DeterministicProvider()
    table_md = (
        "## Segment Margin\n\n"
        "| Segment | Operating Margin |\n"
        "| --- | --- |\n"
        "| Cloud | 31.4% |"
    )
    pages = {"integ_hnsw": [ExtractedRawPage(page_number=1, markdown=table_md, parser_used="docling")]}
    source = PdfSource(doc_id=DocId("integ_hnsw"), domain=DomainId("finance"), raw_bytes=b"%PDF-hnsw-v1")

    v3_corpus = Corpus(
        pg_pool,
        provider,
        profile=PROFILES[ProfileName.V3_HARDENED],
        extractor=_StaticExtractor(pages),
    )
    await v3_corpus.ensure_ready()
    await v3_corpus.ingest([source], force_reingest=True)

    async with pg_pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT indexdef
            FROM pg_indexes
            WHERE schemaname = current_schema()
              AND tablename = 'document_chunks'
              AND indexname = 'idx_chunks_embedding_hnsw'
            """
        )
        row = await cur.fetchone()
        assert row is not None
        assert "halfvec(1536)" in str(row[0])
        assert "halfvec_cosine_ops" in str(row[0])

    hybrid_table = await v3_corpus.retrieve(
        "What was Cloud operating margin?",
        filters=SearchFilter(domain=DomainId("finance"), doc_id=DocId("integ_hnsw"), has_table=True),
    )
    assert isinstance(hybrid_table, GroundedEvidence)
    assert hybrid_table.chunks[0].doc_id == DocId("integ_hnsw")
    assert hybrid_table.chunks[0].has_table is True

    empty_lexical = await v3_corpus.retrieve(
        "???",
        filters=SearchFilter(domain=DomainId("finance"), doc_id=DocId("integ_hnsw")),
    )
    assert isinstance(empty_lexical, (GroundedEvidence, RefusedRetrieval))

    v1_corpus = Corpus(
        pg_pool,
        provider,
        profile=PROFILES[ProfileName.V1_NAIVE],
        extractor=_StaticExtractor(pages),
    )
    await v1_corpus.ingest([source], force_reingest=True)
    dense_only = await v1_corpus.retrieve(
        "What was Cloud operating margin?",
        filters=SearchFilter(domain=DomainId("finance"), doc_id=DocId("integ_hnsw")),
    )
    assert isinstance(dense_only, GroundedEvidence)
    assert dense_only.chunks[0].doc_id == DocId("integ_hnsw")


async def test_hnsw_vector_index_drop_deferred_ingest_and_rebuild(
    pg_pool: AsyncConnectionPool[Any],
) -> None:
    """Dropping HNSW allows bulk ingest without recreating it, and rebuild restores a valid halfvec index."""
    provider = _DeterministicProvider()
    page_md = (
        "## Bulk Ingest Margin\n\n"
        "| Segment | Operating Margin |\n"
        "| --- | --- |\n"
        "| Cloud | 31.4% |"
    )
    pages = {
        "integ_bulk_hnsw": [
            ExtractedRawPage(page_number=1, markdown=page_md, parser_used="docling")
        ]
    }
    source = PdfSource(
        doc_id=DocId("integ_bulk_hnsw"),
        domain=DomainId("finance"),
        raw_bytes=b"%PDF-bulk-hnsw-v1",
    )
    corpus = Corpus(
        pg_pool,
        provider,
        profile=PROFILES[ProfileName.V3_HARDENED],
        extractor=_StaticExtractor(pages),
    )
    await corpus.ensure_ready()

    try:
        dropped = await drop_vector_index(pg_pool)
        assert dropped is True
        assert await drop_vector_index(pg_pool) is False

        await corpus.ensure_ready(create_vector_index=False)
        async with pg_pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT indexname
                FROM pg_indexes
                WHERE schemaname = current_schema()
                  AND tablename = 'document_chunks'
                  AND indexname = %s
                """,
                (HNSW_VECTOR_INDEX_NAME,),
            )
            assert await cur.fetchone() is None

        report = await corpus.ingest([source], force_reingest=True)
        assert report.total_indexed_pages == 1

        decision = await corpus.retrieve(
            "What was Cloud operating margin?",
            filters=SearchFilter(domain=DomainId("finance"), doc_id=DocId("integ_bulk_hnsw")),
        )
        assert isinstance(decision, GroundedEvidence)
        assert decision.chunks[0].doc_id == DocId("integ_bulk_hnsw")

        rebuilt = await rebuild_vector_index(pg_pool, maintenance_work_mem="64MB")
        assert rebuilt.index_name == HNSW_VECTOR_INDEX_NAME
        assert rebuilt.status == "rebuilt"
        assert rebuilt.maintenance_work_mem == "64MB"
        assert rebuilt.concurrently is False

        async with pg_pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT i.indisvalid, pg_get_indexdef(i.indexrelid)
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                JOIN pg_index i ON i.indexrelid = c.oid
                WHERE n.nspname = current_schema()
                  AND c.relname = %s
                """,
                (HNSW_VECTOR_INDEX_NAME,),
            )
            row = await cur.fetchone()
            assert row is not None
            assert bool(row[0]) is True
            indexdef = str(row[1]).lower()
            assert "halfvec" in indexdef
            assert "hnsw" in indexdef

        idempotent = await rebuild_vector_index(pg_pool, maintenance_work_mem="64MB")
        assert idempotent.status == "already_valid"

        concurrent_rebuild = await rebuild_vector_index(
            pg_pool,
            maintenance_work_mem="64MB",
            concurrently=True,
            force=True,
        )
        assert concurrent_rebuild.status == "rebuilt"
        assert concurrent_rebuild.concurrently is True
    finally:
        await rebuild_vector_index(pg_pool)
