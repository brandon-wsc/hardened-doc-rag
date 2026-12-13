#!/usr/bin/env python3
"""Live-Postgres verification helper for verify-hardened-doc-rag."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import sys
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import psycopg
from psycopg_pool import AsyncConnectionPool

from hardened_doc_rag.corpus import Corpus, ExtractedRawPage
from hardened_doc_rag.query_engine import QueryEngine
from hardened_doc_rag.types import (
    PROFILES,
    VECTOR_DIMENSIONS,
    AnsweredOutcome,
    ChatMessage,
    DocId,
    DomainId,
    EmbedPurpose,
    ModelCompletionDone,
    ModelStreamChunk,
    ModelTextDelta,
    PdfSource,
    ProfileName,
    QueryRequest,
    RefusedOutcome,
    SearchFilter,
    Vector,
)


class _DeterministicProvider:
    """Offline ModelProvider stub isolating only the external OpenAI/OpenRouter boundary."""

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
    ) -> AsyncIterator[ModelStreamChunk]:
        _ = (messages, json_schema)
        self.stream_calls += 1
        payload = (
            '{"answer": "Cloud segment operating margin was 31.4% in FY2024.", '
            '"citations": [{"doc_id": "verify_10k", "page_number": 1, "quote": "Cloud | 31.4%"}], '
            '"confidence_note": null}'
        )
        yield ModelTextDelta(delta=payload)
        yield ModelCompletionDone(raw_json=payload, input_tokens=50, output_tokens=25)


class _StaticExtractor:
    def __init__(self, pages_by_doc: dict[str, list[ExtractedRawPage]]) -> None:
        self._pages = pages_by_doc

    async def extract_pages(self, source: PdfSource) -> list[ExtractedRawPage]:
        return self._pages[str(source.doc_id)]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


async def _run_doctor(database_url: str) -> dict[str, Any]:
    async with await psycopg.AsyncConnection.connect(database_url) as conn, conn.cursor() as cur:
        await cur.execute("SELECT version()")
        pg_version = (await cur.fetchone() or ("unknown",))[0]
        await cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ext_row = await cur.fetchone()
        await cur.execute(
            """
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'public' AND table_name IN ('doc_staging', 'document_chunks')
            ORDER BY table_name
            """
        )
        tables = [r[0] for r in await cur.fetchall()]
    return {
        "status": "ok" if ext_row and len(tables) == 2 else "degraded",
        "pg_version": str(pg_version),
        "pgvector_version": str(ext_row[0]) if ext_row else None,
        "tables": tables,
    }


async def _prove_quarantine_fk(pool: AsyncConnectionPool, provider: _DeterministicProvider) -> dict[str, Any]:
    pages = {
        "verify_bad": [
            ExtractedRawPage(page_number=1, markdown="   ", parser_used="docling"),
            ExtractedRawPage(
                page_number=2,
                markdown="Corrupted " + ("\ufffd" * 20) + " financial text.",
                parser_used="docling",
            ),
        ]
    }
    corpus = Corpus(
        pool,
        provider,
        profile=PROFILES[ProfileName.V3_HARDENED],
        extractor=_StaticExtractor(pages),
    )
    await corpus.ensure_ready()
    source = PdfSource(doc_id=DocId("verify_bad"), domain=DomainId("finance"), raw_bytes=b"%PDF-bad")
    report = await corpus.ingest([source], force_reingest=True)

    # Attempt to bypass Python types with raw SQL INSERT into document_chunks for a QUARANTINED staging row
    fk_sqlstate: str | None = None
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT staging_id FROM doc_staging WHERE doc_id = 'verify_bad' AND status = 'QUARANTINED' LIMIT 1"
        )
        row = await cur.fetchone()
        if row is None:
            raise RuntimeError("Expected QUARANTINED staging row")
        quarantined_id = row[0]
        zero_vec = "[" + ",".join(["0"] * VECTOR_DIMENSIONS) + "]"
        try:
            await cur.execute(
                """
                INSERT INTO document_chunks (
                    chunk_id, staging_id, doc_id, page_number, chunk_index,
                    domain, profile, has_table, content, embedding
                ) VALUES (%s, %s, 'verify_bad', 1, 0, 'finance', 'v3_hardened', false, 'illegal', %s::vector)
                """,
                (uuid4(), quarantined_id, zero_vec),
            )
            await conn.commit()
        except psycopg.errors.ForeignKeyViolation as exc:
            fk_sqlstate = exc.sqlstate
            await conn.rollback()

    _require(
        report.total_quarantined_pages == 2,
        f"Expected 2 quarantined pages, got {report.total_quarantined_pages}",
    )
    _require(
        report.total_indexed_pages == 0,
        f"Expected 0 indexed pages, got {report.total_indexed_pages}",
    )
    _require(
        fk_sqlstate == "23503",
        f"Expected SQLSTATE 23503 ForeignKeyViolation, got {fk_sqlstate}",
    )
    return {
        "passed": True,
        "quarantined_pages": report.total_quarantined_pages,
        "raw_sql_fk_sqlstate": fk_sqlstate,
    }


async def _prove_hybrid_refusal(pool: AsyncConnectionPool, provider: _DeterministicProvider) -> dict[str, Any]:
    table_md = (
        "## Segment Margin\n\n"
        "Operating margin across primary reporting segments for FY2024:\n\n"
        "| Segment | Operating Margin |\n"
        "| --- | --- |\n"
        "| Cloud | 31.4% |\n"
        "| Enterprise | 22.1% |"
    )
    corpus = Corpus(
        pool,
        provider,
        profile=PROFILES[ProfileName.V3_HARDENED],
        extractor=_StaticExtractor(
            {"verify_10k": [ExtractedRawPage(page_number=1, markdown=table_md, parser_used="docling")]}
        ),
    )
    await corpus.ensure_ready()
    source = PdfSource(doc_id=DocId("verify_10k"), domain=DomainId("finance"), raw_bytes=b"%PDF-10k-v1")
    await corpus.ingest([source], force_reingest=True)

    engine = QueryEngine(corpus, provider)
    in_domain = await engine.ask(
        QueryRequest(query="What was Cloud operating margin?", filters=SearchFilter(domain=DomainId("finance")))
    ).collect()
    calls_after_in_domain = provider.stream_calls

    out_of_domain = await engine.ask(
        QueryRequest(query="How do I bake sourdough bread?", filters=SearchFilter(domain=DomainId("finance")))
    ).collect()
    calls_after_ood = provider.stream_calls

    if not isinstance(in_domain, AnsweredOutcome):
        raise RuntimeError(f"Expected AnsweredOutcome, got {type(in_domain).__name__}")
    _require(
        in_domain.answer.citations[0].page_number == 1,
        f"Expected citation page 1, got {in_domain.answer.citations[0].page_number}",
    )
    if not isinstance(out_of_domain, RefusedOutcome):
        raise RuntimeError(f"Expected RefusedOutcome, got {type(out_of_domain).__name__}")
    _require(
        calls_after_ood == calls_after_in_domain,
        f"Refused query must NOT call LLM (delta={calls_after_ood - calls_after_in_domain})",
    )
    return {
        "passed": True,
        "in_domain_outcome": "AnsweredOutcome",
        "in_domain_dense_similarity": round(in_domain.trace.max_dense_similarity, 4),
        "ood_outcome": "RefusedOutcome",
        "ood_dense_similarity": round(out_of_domain.trace.max_dense_similarity, 4),
        "llm_calls_on_ood": calls_after_ood - calls_after_in_domain,
    }


async def _prove_idempotent_reingest(pool: AsyncConnectionPool, provider: _DeterministicProvider) -> dict[str, Any]:
    page_md = (
        "Consolidated statements of cash flows for fiscal year 2024 show strong operating cash generation "
        "driven by enterprise cloud subscriptions and disciplined capital allocation."
    )
    pages = {
        "verify_idem": [ExtractedRawPage(page_number=1, markdown=page_md, parser_used="docling")],
        "verify_idem_copy": [ExtractedRawPage(page_number=1, markdown=page_md, parser_used="docling")],
    }
    corpus = Corpus(
        pool,
        provider,
        profile=PROFILES[ProfileName.V3_HARDENED],
        extractor=_StaticExtractor(pages),
    )
    await corpus.ensure_ready()
    src_v1 = PdfSource(doc_id=DocId("verify_idem"), domain=DomainId("finance"), raw_bytes=b"%PDF-idem-v1")
    first = await corpus.ingest([src_v1], force_reingest=True)
    second = await corpus.ingest([src_v1])
    # Revised bytes under same doc_id (identical text) must NOT self-quarantine
    src_v2 = PdfSource(doc_id=DocId("verify_idem"), domain=DomainId("finance"), raw_bytes=b"%PDF-idem-v2")
    revised = await corpus.ingest([src_v2])
    # Identical bytes under a NEW doc_id must route to EXACT_DUPLICATE without UniqueViolation
    src_copy = PdfSource(doc_id=DocId("verify_idem_copy"), domain=DomainId("finance"), raw_bytes=b"%PDF-idem-v2")
    dup_copy = await corpus.ingest([src_copy], force_reingest=True)

    _require(first.documents[0].indexed_pages == 1, f"Expected first indexed_pages=1, got {first.documents[0].indexed_pages}")
    _require(second.documents[0].skipped_idempotent is True, "Expected second ingest skipped_idempotent=True")
    _require(revised.documents[0].indexed_pages == 1, f"Expected revised indexed_pages=1, got {revised.documents[0].indexed_pages}")
    _require(revised.documents[0].quarantined_pages == 0, f"Expected revised quarantined_pages=0, got {revised.documents[0].quarantined_pages}")
    _require(dup_copy.documents[0].quarantined_pages == 1, f"Expected dup_copy quarantined_pages=1, got {dup_copy.documents[0].quarantined_pages}")
    return {
        "passed": True,
        "first_indexed": first.documents[0].indexed_pages,
        "second_skipped_idempotent": second.documents[0].skipped_idempotent,
        "revised_indexed_without_self_quarantine": revised.documents[0].indexed_pages,
        "new_doc_id_duplicate_quarantined": dup_copy.documents[0].quarantined_pages,
    }


async def _run(mode: str, database_url: str, evidence_dir: pathlib.Path | None) -> int:
    if mode == "doctor":
        result = await _run_doctor(database_url)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "ok" else 1

    provider = _DeterministicProvider()
    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "mode": mode,
        "checks": {},
    }
    async with AsyncConnectionPool(conninfo=database_url, open=False) as pool:
        await pool.open()
        if mode in ("quarantine-fk", "full"):
            results["checks"]["quarantine_fk"] = await _prove_quarantine_fk(pool, provider)
        if mode in ("hybrid-refusal", "full"):
            results["checks"]["hybrid_refusal"] = await _prove_hybrid_refusal(pool, provider)
        if mode in ("idempotent-reingest", "full"):
            results["checks"]["idempotent_reingest"] = await _prove_idempotent_reingest(pool, provider)

    results["all_passed"] = all(c.get("passed") for c in results["checks"].values())
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "proof.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        lines = [
            f"# Verification Proof — `hardened-doc-rag` ({mode})",
            f"- Timestamp: `{results['timestamp_utc']}`",
            f"- All passed: `{results['all_passed']}`",
            "",
        ]
        for name, detail in results["checks"].items():
            lines.append(f"## {name}")
            lines.append("```json")
            lines.append(json.dumps(detail, indent=2))
            lines.append("```")
        (evidence_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(results, indent=2))
    return 0 if results["all_passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["doctor", "quarantine-fk", "hybrid-refusal", "idempotent-reingest", "full"],
        default="full",
    )
    parser.add_argument("--evidence-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    database_url = os.environ.get(
        "DATABASE_URL",
        "postgresql://rag:rag_dev_password@localhost:5432/hardened_doc_rag",
    )
    return asyncio.run(_run(args.mode, database_url, args.evidence_dir))


if __name__ == "__main__":
    sys.exit(main())
