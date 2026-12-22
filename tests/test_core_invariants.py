"""Unit tests proving core structural invariants without live DB or network calls."""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from datasketch import MinHashLSH
from pydantic import ValidationError

from hardened_doc_rag.config import AppSettings
from hardened_doc_rag.corpus import (
    HNSW_VECTOR_INDEX_NAME,
    MINHASH_LSH_THRESHOLD,
    MINHASH_NUM_PERM,
    Corpus,
    DiskCachedPdfExtractor,
    DiskCachedVisualDescriber,
    DoclingOcrMode,
    ExtractedRawPage,
    ParserUnavailableError,
    PdfReadFailure,
    PreparseDocumentResult,
    _DoclingWithFallbackExtractor,
    _IndexedPageWrite,
    _is_sparse_document,
    _PreparsePassConfig,
    _PreparsePassOutcome,
    _strip_hnsw_index_ddl,
    build_dense_retrieval_sql,
    build_hybrid_retrieval_sql,
    build_lexical_tsquery,
    build_minhash,
    chunk_preserving_tables,
    compact_markdown_table,
    compute_sha256,
    deserialize_minhash,
    evaluate_post_rerank_gate,
    evaluate_refusal_gate,
    has_image_placeholders,
    inspect_page,
    merge_visual_description,
    preparse_pdfs,
    serialize_minhash,
    validate_maintenance_work_mem,
)
from hardened_doc_rag.types import (
    PROFILES,
    VECTOR_DIMENSIONS,
    ChatMessage,
    ChunkId,
    Citation,
    CitedAnswer,
    CleanedPage,
    DocId,
    DomainId,
    EmbedPurpose,
    GenerationOptions,
    GenerationPolicy,
    GroundedEvidence,
    ModelStreamChunk,
    PdfSource,
    ProfileName,
    QuarantinedPage,
    QuarantineReason,
    RefusalReason,
    RefusedRetrieval,
    RelevanceThresholds,
    ScoredChunk,
    SearchFilter,
    Sha256Hex,
    StagingId,
    Vector,
)


def _sample_source() -> PdfSource:
    return PdfSource(
        doc_id=DocId("10k_2024"),
        domain=DomainId("finance"),
        raw_bytes=b"%PDF-1.4 fake bytes",
    )


def _sample_chunk(
    *,
    doc_id: str = "10k_2024",
    page_number: int = 12,
    dense: float = 0.72,
    bm25: float = 0.30,
    rrf: float = 0.032,
    rerank_score: float | None = None,
) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=ChunkId(uuid4()),
        doc_id=DocId(doc_id),
        page_number=page_number,
        domain=DomainId("finance"),
        has_table=True,
        content="| Segment | Revenue |\n| --- | --- |\n| Cloud | $10B |",
        dense_similarity=dense,
        bm25_score=bm25,
        rrf_score=rrf,
        rerank_score=rerank_score,
    )


class TestQuarantineGate:
    def test_empty_page_is_quarantined(self) -> None:
        source = _sample_source()
        outcome = inspect_page(
            ExtractedRawPage(page_number=1, markdown="   \n\t  ", parser_used="docling"),
            source=source,
            file_sha256=compute_sha256(source.raw_bytes),
            profile=PROFILES[ProfileName.V3_HARDENED],
            exact_seen=set(),
        )
        assert isinstance(outcome, QuarantinedPage)
        assert outcome.reason == QuarantineReason.EMPTY_PAGE

    def test_image_placeholder_only_page_is_quarantined_even_above_40_raw_chars(self) -> None:
        source = _sample_source()
        raw_md = "\n\n".join(["<!-- image -->"] * 4)  # 62 raw chars, 0 prose chars
        outcome = inspect_page(
            ExtractedRawPage(page_number=8, markdown=raw_md, parser_used="docling"),
            source=source,
            file_sha256=compute_sha256(source.raw_bytes),
            profile=PROFILES[ProfileName.V3_HARDENED],
            exact_seen=set(),
        )
        assert isinstance(outcome, QuarantinedPage)
        assert outcome.reason == QuarantineReason.INSUFFICIENT_TEXT
        assert "4 image placeholder(s)" in outcome.detail

    async def test_disk_cached_pdf_extractor_reuses_sha256_cache(self, tmp_path: Path) -> None:
        calls = 0

        class _CountingExtractor:
            async def extract_pages(self, source: PdfSource) -> list[ExtractedRawPage]:
                nonlocal calls
                calls += 1
                _ = source
                return [ExtractedRawPage(page_number=1, markdown="# Cached Page", parser_used="docling")]

        cached = DiskCachedPdfExtractor(tmp_path / "parse_cache", inner=_CountingExtractor())
        src = _sample_source()

        first = await cached.extract_pages(src)
        second = await cached.extract_pages(src)
        assert calls == 1
        assert first == second
        assert first[0].markdown == "# Cached Page"

    def test_compact_markdown_table_strips_docling_padding(self) -> None:
        padded = (
            "| ACCOUNT            | AMOUNT           |\n"
            "|--------------------|:----------------:|\n"
            "| 1089200   UTILITY  |   18,443.87      |"
        )
        compacted = compact_markdown_table(padded)
        assert compacted == (
            "| ACCOUNT | AMOUNT |\n"
            "| --- | :---: |\n"
            "| 1089200 UTILITY | 18,443.87 |"
        )

    def test_build_lexical_tsquery_extracts_or_terms_safely(self) -> None:
        q = "How much funding was designated under code 1089200 (utility & bulk-buying)?"
        assert build_lexical_tsquery(q) == "funding | designated | code | 1089200 | utility | bulk | buying"
        assert build_lexical_tsquery("??? !!!") == ""

    def test_garbled_encoding_is_quarantined_in_v3_but_passes_v1(self) -> None:
        source = _sample_source()
        garbled = "Revenue report " + ("\ufffd" * 20) + " for fiscal year 2024."
        raw = ExtractedRawPage(page_number=2, markdown=garbled, parser_used="pymupdf_pdfplumber")
        file_sha = compute_sha256(source.raw_bytes)

        v3_outcome = inspect_page(
            raw,
            source=source,
            file_sha256=file_sha,
            profile=PROFILES[ProfileName.V3_HARDENED],
            exact_seen=set(),
        )
        assert isinstance(v3_outcome, QuarantinedPage)
        assert v3_outcome.reason == QuarantineReason.CORRUPTED_ENCODING

        v1_outcome = inspect_page(
            raw,
            source=source,
            file_sha256=file_sha,
            profile=PROFILES[ProfileName.V1_NAIVE],
            exact_seen=set(),
        )
        assert isinstance(v1_outcome, CleanedPage)

    def test_exact_and_near_duplicate_pages_are_quarantined(self) -> None:
        source = _sample_source()
        file_sha = compute_sha256(source.raw_bytes)
        profile = PROFILES[ProfileName.V3_HARDENED]
        text = (
            "Consolidated statements of operations for the fiscal year ended December 31, 2024. "
            "Total operating revenue increased by 14 percent year over year across all reporting segments."
        )
        exact_seen: set[Sha256Hex] = set()
        lsh = MinHashLSH(threshold=MINHASH_LSH_THRESHOLD, num_perm=MINHASH_NUM_PERM)

        first = inspect_page(
            ExtractedRawPage(page_number=1, markdown=text, parser_used="docling"),
            source=source,
            file_sha256=file_sha,
            profile=profile,
            exact_seen=exact_seen,
            lsh_index=lsh,
        )
        assert isinstance(first, CleanedPage)
        assert first.minhash_signature is not None
        exact_seen.add(first.content_sha256)
        lsh.insert(str(first.staging_id), deserialize_minhash(first.minhash_signature))

        exact_dup = inspect_page(
            ExtractedRawPage(page_number=2, markdown=text, parser_used="docling"),
            source=source,
            file_sha256=file_sha,
            profile=profile,
            exact_seen=exact_seen,
            lsh_index=lsh,
        )
        assert isinstance(exact_dup, QuarantinedPage)
        assert exact_dup.reason == QuarantineReason.EXACT_DUPLICATE

        near_text = text + " Note 1."
        near_dup = inspect_page(
            ExtractedRawPage(page_number=3, markdown=near_text, parser_used="docling"),
            source=source,
            file_sha256=file_sha,
            profile=profile,
            exact_seen=exact_seen,
            lsh_index=lsh,
        )
        assert isinstance(near_dup, QuarantinedPage)
        assert near_dup.reason == QuarantineReason.NEAR_DUPLICATE
        assert build_minhash(text).jaccard(build_minhash(near_text)) >= MINHASH_LSH_THRESHOLD


class TestTablePreservingChunking:
    def test_oversized_markdown_table_is_never_split(self) -> None:
        rows = [f"| Row {i} | ${i * 100}M | +{i}% |" for i in range(1, 35)]
        table_md = "\n".join(["| Metric | FY2024 | YoY |", "| --- | --- | --- |", *rows])
        markdown = f"## Segment Results\n\nIntro paragraph before table.\n\n{table_md}\n\nClosing note."

        page = CleanedPage(
            staging_id=StagingId(uuid4()),
            doc_id=DocId("10k_2024"),
            domain=DomainId("finance"),
            page_number=7,
            file_sha256=compute_sha256(b"file"),
            content_sha256=compute_sha256(markdown.encode("utf-8")),
            markdown=markdown,
        )

        # Force tight token limit smaller than the table itself
        chunks = chunk_preserving_tables(page, max_tokens=25, prose_overlap_tokens=5)
        table_chunks = [c for c in chunks if c.has_table]

        assert len(table_chunks) == 1
        assert table_chunks[0].oversized_table is True
        assert table_md in table_chunks[0].content
        assert "## Segment Results" in table_chunks[0].content

    def test_table_binds_heading_breadcrumb_caption_units_and_footnotes(self) -> None:
        rows = [f"| Arr {i} | {i * 10}% | {i * 5}% |" for i in range(1, 20)]
        table_md = "\n".join(["| Arrangement | Year 1 | Year 2 |", "| --- | --- | --- |", *rows])
        markdown = (
            "# Annual Financial Review\n\n"
            "## Exceptional Access\n\n"
            "Table 3. Exceptional Access Under Fund Arrangements\n\n"
            "(In percent of quota at approval, unless otherwise indicated)\n\n"
            f"{table_md}\n\n"
            "Sources: Executive Board documents.\n\n"
            "1/ Reflects amounts and duration agreed at approval.\n\n"
            "Unrelated next paragraph."
        )
        page = CleanedPage(
            staging_id=StagingId(uuid4()),
            doc_id=DocId("3331210"),
            domain=DomainId("finance"),
            page_number=22,
            file_sha256=compute_sha256(b"file"),
            content_sha256=compute_sha256(markdown.encode("utf-8")),
            markdown=markdown,
        )

        chunks = chunk_preserving_tables(page, max_tokens=40, prose_overlap_tokens=5)
        table_chunks = [c for c in chunks if c.has_table]

        assert len(table_chunks) == 1
        content = table_chunks[0].content
        assert "# Annual Financial Review" in content
        assert "## Exceptional Access" in content
        assert "Table 3. Exceptional Access Under Fund Arrangements" in content
        assert "(In percent of quota at approval, unless otherwise indicated)" in content
        assert table_md in content
        assert "Sources: Executive Board documents." in content
        assert "1/ Reflects amounts and duration agreed at approval." in content
        assert "Unrelated next paragraph." not in content

    def test_heading_breadcrumb_pops_sibling_headings(self) -> None:
        markdown = (
            "# Report\n\n"
            "## Section A\n\n"
            "Alpha section detailed narrative filling the first chunk budget completely.\n\n"
            "## Section B\n\n"
            "Beta text."
        )
        page = CleanedPage(
            staging_id=StagingId(uuid4()),
            doc_id=DocId("doc_h"),
            domain=DomainId("finance"),
            page_number=1,
            file_sha256=compute_sha256(b"file"),
            content_sha256=compute_sha256(markdown.encode("utf-8")),
            markdown=markdown,
        )

        chunks = chunk_preserving_tables(page, max_tokens=12, prose_overlap_tokens=0)
        beta_chunks = [c for c in chunks if "Beta text." in c.content]
        assert len(beta_chunks) == 1
        assert "# Report" in beta_chunks[0].content
        assert "## Section B" in beta_chunks[0].content
        assert "## Section A" not in beta_chunks[0].content

    def test_short_sibling_headings_pack_without_over_fragmenting(self) -> None:
        markdown = (
            "# Report\n\n"
            "## Section A\n\n"
            "Short alpha.\n\n"
            "## Section B\n\n"
            "Short beta."
        )
        page = CleanedPage(
            staging_id=StagingId(uuid4()),
            doc_id=DocId("doc_pack"),
            domain=DomainId("finance"),
            page_number=1,
            file_sha256=compute_sha256(b"file"),
            content_sha256=compute_sha256(markdown.encode("utf-8")),
            markdown=markdown,
        )

        chunks = chunk_preserving_tables(page, max_tokens=512, prose_overlap_tokens=0)
        assert len(chunks) == 1
        assert "## Section A" in chunks[0].content
        assert "## Section B" in chunks[0].content


class TestDeterministicRefusalGate:
    def test_low_dense_and_low_bm25_short_circuits_before_llm(self) -> None:
        thresholds = RelevanceThresholds(
            min_dense_similarity=0.35,
            lexical_rescue_dense_floor=0.22,
            lexical_rescue_min_bm25=0.15,
        )
        ood_chunk = _sample_chunk(dense=0.18, bm25=0.02, rrf=0.032)

        decision = evaluate_refusal_gate("How do I bake sourdough bread?", [ood_chunk], thresholds)
        assert isinstance(decision, RefusedRetrieval)
        assert decision.reason == RefusalReason.BELOW_RELEVANCE_THRESHOLD

    def test_lexical_rescue_allows_exact_financial_term_match(self) -> None:
        thresholds = RelevanceThresholds(
            min_dense_similarity=0.35,
            lexical_rescue_dense_floor=0.22,
            lexical_rescue_min_bm25=0.15,
        )
        chunk = _sample_chunk(dense=0.26, bm25=0.40, rrf=0.031)

        decision = evaluate_refusal_gate("ASC 606 deferred revenue", [chunk], thresholds)
        assert isinstance(decision, GroundedEvidence)

    def test_grounded_evidence_type_rejects_sub_threshold_construction(self) -> None:
        thresholds = RelevanceThresholds(min_dense_similarity=0.35)
        low_chunk = _sample_chunk(dense=0.10, bm25=0.0)

        with pytest.raises(ValueError, match="GroundedEvidence invariant violated"):
            GroundedEvidence(
                query="out of domain",
                chunks=(low_chunk,),
                max_dense_similarity=0.10,
                max_bm25_score=0.0,
                top_rrf_score=0.032,
                thresholds=thresholds,
                gate_bypassed=False,
            )

    def test_grounded_evidence_type_rejects_sub_threshold_rerank_score(self) -> None:
        thresholds = RelevanceThresholds(min_rerank_score=0.05)
        chunk = _sample_chunk(dense=0.72, bm25=0.35, rerank_score=0.02)

        with pytest.raises(
            ValueError,
            match="GroundedEvidence invariant violated: rerank score below refusal threshold",
        ):
            GroundedEvidence(
                query="adjacent domain query",
                chunks=(chunk,),
                max_dense_similarity=0.72,
                max_bm25_score=0.35,
                top_rrf_score=0.032,
                thresholds=thresholds,
                gate_bypassed=False,
            )

    def test_post_rerank_gate_refuses_below_threshold_and_passes_at_floor(self) -> None:
        thresholds = RelevanceThresholds(min_rerank_score=0.05)
        base_chunk = _sample_chunk(dense=0.65, bm25=0.30)
        base_decision = GroundedEvidence(
            query="Cross-domain hard OOD query",
            chunks=(base_chunk,),
            max_dense_similarity=0.65,
            max_bm25_score=0.30,
            top_rrf_score=0.032,
            thresholds=thresholds,
        )

        low_chunks = (
            _sample_chunk(dense=0.65, bm25=0.30, rerank_score=0.0425),
            _sample_chunk(dense=0.55, bm25=0.20, rerank_score=0.0110),
        )
        refused = evaluate_post_rerank_gate(base_decision, low_chunks, enforce_gate=True)
        assert isinstance(refused, RefusedRetrieval)
        assert refused.reason == RefusalReason.LOW_RERANK_SCORE
        assert refused.max_rerank_score == pytest.approx(0.0425)
        assert refused.candidates_inspected == low_chunks

        at_floor = (_sample_chunk(dense=0.65, bm25=0.30, rerank_score=0.05),)
        passed = evaluate_post_rerank_gate(base_decision, at_floor, enforce_gate=True)
        assert isinstance(passed, GroundedEvidence)
        assert passed.chunks == at_floor

        bypassed = evaluate_post_rerank_gate(base_decision, low_chunks, enforce_gate=False)
        assert isinstance(bypassed, GroundedEvidence)
        assert bypassed.gate_bypassed is True

        fallback = (_sample_chunk(dense=0.65, bm25=0.30, rerank_score=None),)
        passed_fallback = evaluate_post_rerank_gate(base_decision, fallback, enforce_gate=True)
        assert isinstance(passed_fallback, GroundedEvidence)
        assert passed_fallback.chunks == fallback

    def test_default_min_rerank_score_calibrated_for_full_corpus(self) -> None:
        from hardened_doc_rag.config import AppSettings
        from hardened_doc_rag.providers import _VLM_SYSTEM_PROMPT

        assert RelevanceThresholds().min_rerank_score == pytest.approx(0.15)
        assert AppSettings(_env_file=None).min_rerank_score == pytest.approx(0.15)  # type: ignore[call-arg]
        assert "readable text embedded inside images" in _VLM_SYSTEM_PROMPT
        assert "NO_VISUAL_DATA" in _VLM_SYSTEM_PROMPT


class TestCitedAnswerValidation:
    def test_rejects_hallucinated_page_citation(self) -> None:
        payload = {
            "answer": "Cloud revenue was $10B.",
            "citations": [{"doc_id": "10k_2024", "page_number": 99, "quote": "Cloud $10B"}],
        }
        with pytest.raises(ValidationError, match="Hallucinated citation"):
            CitedAnswer.model_validate(
                payload,
                context={"allowed_pages": frozenset({("10k_2024", 12)})},
            )

    def test_accepts_grounded_page_citation(self) -> None:
        payload = {
            "answer": "Cloud revenue was $10B.",
            "citations": [{"doc_id": "10k_2024", "page_number": 12, "quote": "Cloud $10B"}],
        }
        cited = CitedAnswer.model_validate(
            payload,
            context={"allowed_pages": frozenset({("10k_2024", 12)})},
        )
        assert cited.citations[0].page_number == 12


class _FakeVisualDescriber:
    def __init__(self, *, model_id: str, response: str) -> None:
        self._model_id = model_id
        self._response = response
        self.calls = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    async def describe_page(
        self,
        *,
        image_png: bytes,
        page_number: int,
    ) -> str:
        _ = (image_png, page_number)
        self.calls += 1
        return self._response


class TestVlmVisualEnrichment:
    def test_merge_visual_description_rescues_chart_page_from_quarantine(self) -> None:
        raw_md = "<!-- image -->\n<!-- image -->"
        assert has_image_placeholders(raw_md) is True

        vlm_md = (
            "```markdown\n"
            "#### Figure 3: Retirement Plans\n\n"
            "| Generation | % Retiring Later |\n"
            "| --- | --- |\n"
            "| Millennials | 68% |\n"
            "```"
        )
        merged = merge_visual_description(raw_md, vlm_md)
        assert "<!-- image -->" not in merged
        assert "```" not in merged
        assert "| Millennials | 68% |" in merged

        source = _sample_source()
        outcome = inspect_page(
            ExtractedRawPage(page_number=6, markdown=merged, parser_used="docling+vlm"),
            source=source,
            file_sha256=compute_sha256(source.raw_bytes),
            profile=PROFILES[ProfileName.V3_HARDENED],
            exact_seen=set(),
            lsh_index=None,
        )
        assert isinstance(outcome, CleanedPage)

    def test_no_visual_data_preserves_quarantine_for_decorative_image_page(self) -> None:
        raw_md = "<!-- image -->\n<!-- image -->"
        merged = merge_visual_description(raw_md, "NO_VISUAL_DATA")
        assert merged == raw_md

        source = _sample_source()
        outcome = inspect_page(
            ExtractedRawPage(page_number=8, markdown=merged, parser_used="docling"),
            source=source,
            file_sha256=compute_sha256(source.raw_bytes),
            profile=PROFILES[ProfileName.V3_HARDENED],
            exact_seen=set(),
            lsh_index=None,
        )
        assert isinstance(outcome, QuarantinedPage)
        assert outcome.reason == QuarantineReason.INSUFFICIENT_TEXT

    async def test_disk_cached_visual_describer_partitions_by_model_and_skips_empty(
        self, tmp_path: Path
    ) -> None:
        img = b"fake-png-bytes-page-6"
        inner_a = _FakeVisualDescriber(model_id="nvidia/nemotron:free", response="| A | 1 |")
        cached_a = DiskCachedVisualDescriber(tmp_path, inner_a)

        first = await cached_a.describe_page(image_png=img, page_number=6)
        second = await cached_a.describe_page(image_png=img, page_number=6)
        assert first == "| A | 1 |"
        assert second == "| A | 1 |"
        assert inner_a.calls == 1

        # Different VLM model must not reuse the previous model's cache entry
        inner_b = _FakeVisualDescriber(model_id="qwen/qwen4-35b-a3b", response="| B | 2 |")
        cached_b = DiskCachedVisualDescriber(tmp_path, inner_b)
        other = await cached_b.describe_page(image_png=img, page_number=6)
        assert other == "| B | 2 |"
        assert inner_b.calls == 1

        # Empty response must not be persisted to disk
        inner_empty = _FakeVisualDescriber(model_id="empty/model", response="   ")
        cached_empty = DiskCachedVisualDescriber(tmp_path, inner_empty)
        await cached_empty.describe_page(image_png=img, page_number=6)
        await cached_empty.describe_page(image_png=img, page_number=6)
        assert inner_empty.calls == 2


class TestGenerationContractsAndConfig:
    def test_citation_normalizes_and_truncates_long_quote(self) -> None:
        long_quote = "  " + ("revenue growth " * 60) + "  "
        citation = Citation(doc_id="10k_2024", page_number=1, quote=long_quote)
        assert len(citation.quote) <= 600
        assert citation.quote.endswith("...")
        assert not citation.quote.startswith(" ")

        with pytest.raises(ValidationError):
            Citation(doc_id="10k_2024", page_number=1, quote="   ")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"total_deadline_seconds": 0.0},
            {"total_deadline_seconds": -1.0},
            {"ttft_timeout_seconds": 0.0},
            {"chunk_timeout_seconds": -0.5},
            {"attempt_timeout_seconds": 0.0},
            {"visual_inspection_budget_seconds": -1.0},
            {"circuit_cooldown_seconds": 0.0},
            {"hedge_delay_seconds": 0.0},
            {"hedge_delay_seconds": -2.0},
            {"retry_temperature": 2.1},
            {"retry_temperature": -0.1},
            {"retry_frequency_penalty": -0.1},
            {"max_transport_retries": -1},
            {"circuit_failure_threshold": 0},
        ],
    )
    def test_generation_policy_rejects_invalid_bounds(self, kwargs: dict[str, float | int]) -> None:
        with pytest.raises(ValueError):
            GenerationPolicy(**kwargs)  # type: ignore[arg-type]

    def test_app_settings_fallback_models_and_generation_policy(self) -> None:
        settings = AppSettings(
            _env_file=None,  # type: ignore[call-arg]
            llm_model="primary/model",
            fallback_llm_models=" primary/model , fallback/a , , fallback/b , fallback/a ",
            gen_total_deadline_seconds=60.0,
            gen_ttft_timeout_seconds=12.0,
            gen_chunk_timeout_seconds=9.0,
            gen_attempt_timeout_seconds=30.0,
            gen_hedge_delay_seconds=4.5,
            query_vlm_budget_seconds=11.0,
            gen_max_transport_retries=3,
            gen_circuit_failure_threshold=4,
            gen_circuit_cooldown_seconds=45.0,
            gen_max_consecutive_whitespace=300,
            gen_retry_temperature=0.35,
            gen_retry_frequency_penalty=0.4,
        )
        assert settings.resolved_fallback_llm_models == ("fallback/a", "fallback/b")
        policy = settings.generation_policy
        assert policy.total_deadline_seconds == 60.0
        assert policy.ttft_timeout_seconds == 12.0
        assert policy.chunk_timeout_seconds == 9.0
        assert policy.attempt_timeout_seconds == 30.0
        assert policy.hedge_delay_seconds == 4.5
        assert policy.visual_inspection_budget_seconds == 11.0
        assert policy.max_transport_retries == 3
        assert policy.circuit_failure_threshold == 4
        assert policy.circuit_cooldown_seconds == 45.0
        assert policy.max_consecutive_whitespace == 300
        assert policy.retry_temperature == 0.35
        assert policy.retry_frequency_penalty == 0.4

    def test_vlm_model_defaults_to_qwen4_35b_a3b(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("VLM_MODEL", raising=False)
        settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.vlm_model == "qwen/qwen4-35b-a3b"

    def test_default_settings_match_domain_policy(self) -> None:
        settings = AppSettings.model_construct()
        assert settings.relevance_thresholds == RelevanceThresholds()
        assert settings.generation_policy == GenerationPolicy()


class _FakeEmbedProvider:
    @property
    def dimensions(self) -> int:
        return VECTOR_DIMENSIONS

    async def embed(self, texts: Sequence[str], *, purpose: EmbedPurpose) -> list[Vector]:
        _ = purpose
        zero_vec: Vector = tuple(0.0 for _ in range(VECTOR_DIMENSIONS))
        return [zero_vec for _ in texts]

    async def stream_structured(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any],
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[ModelStreamChunk]:
        _ = (messages, json_schema, options)
        if False:
            yield  # pragma: no cover


class _InMemoryStagingCursor:
    def __init__(self, pool: _InMemoryStagingPool) -> None:
        self._pool = pool
        self._rows: list[tuple[Any, ...]] = []
        self._result_sets: list[list[tuple[Any, ...]]] = []
        self._result_idx = 0

    async def __aenter__(self) -> _InMemoryStagingCursor:
        return self

    async def __aexit__(self, *args: object) -> None:
        _ = args

    def _run_statement(
        self, normalized: str, params: tuple[Any, ...] | None
    ) -> list[tuple[Any, ...]]:
        if "SELECT staging_id, doc_id, content_sha256, minhash_signature FROM doc_staging" in normalized:
            assert params is not None
            profile, domain = params
            return [
                (
                    row["staging_id"],
                    row["doc_id"],
                    row["content_sha256"],
                    row["minhash_signature"],
                )
                for row in self._pool.staging_rows.values()
                if row["profile"] == profile
                and row["domain"] == domain
                and row["status"] == "INDEXED"
            ]
        if "SELECT page_number, file_sha256, status FROM doc_staging" in normalized:
            assert params is not None
            profile, domain, doc_id = params
            return [
                (row["page_number"], row["file_sha256"], row["status"])
                for row in self._pool.staging_rows.values()
                if row["profile"] == profile
                and row["domain"] == domain
                and row["doc_id"] == doc_id
            ]
        if normalized.startswith("DELETE FROM doc_staging"):
            assert params is not None
            profile, domain, doc_id = params
            keys_to_delete = [
                key
                for key, row in self._pool.staging_rows.items()
                if row["profile"] == profile
                and row["domain"] == domain
                and row["doc_id"] == doc_id
            ]
            deleted_ids = {self._pool.staging_rows[key]["staging_id"] for key in keys_to_delete}
            for key in keys_to_delete:
                del self._pool.staging_rows[key]
            if deleted_ids:
                self._pool.chunk_rows = [
                    chunk for chunk in self._pool.chunk_rows if chunk["staging_id"] not in deleted_ids
                ]
            return []
        if normalized.startswith("DELETE FROM document_chunks"):
            assert params is not None
            profile, domain, staging_ids = params
            id_set = set(staging_ids)
            self._pool.chunk_rows = [
                chunk
                for chunk in self._pool.chunk_rows
                if not (
                    chunk["profile"] == profile
                    and chunk["domain"] == domain
                    and chunk["staging_id"] in id_set
                )
            ]
            return []
        if "INSERT INTO doc_staging" in normalized and "'INDEXED'" in normalized:
            assert params is not None
            (
                staging_id,
                doc_id,
                page_number,
                domain,
                profile,
                file_sha256,
                content_sha256,
                cleaned_markdown,
                minhash_signature,
            ) = params
            key = (profile, domain, doc_id, page_number)
            existing = self._pool.staging_rows.get(key)
            persisted_id = existing["staging_id"] if existing is not None else staging_id
            self._pool.staging_rows[key] = {
                "staging_id": persisted_id,
                "doc_id": doc_id,
                "page_number": page_number,
                "domain": domain,
                "profile": profile,
                "file_sha256": file_sha256,
                "content_sha256": content_sha256,
                "status": "INDEXED",
                "cleaned_markdown": cleaned_markdown,
                "minhash_signature": minhash_signature,
            }
            return [(persisted_id,)]
        if "INSERT INTO doc_staging" in normalized and "'QUARANTINED'" in normalized:
            assert params is not None
            (
                staging_id,
                doc_id,
                page_number,
                domain,
                profile,
                file_sha256,
                content_sha256,
                _reason,
                _detail,
            ) = params
            key = (profile, domain, doc_id, page_number)
            self._pool.staging_rows[key] = {
                "staging_id": staging_id,
                "doc_id": doc_id,
                "page_number": page_number,
                "domain": domain,
                "profile": profile,
                "file_sha256": file_sha256,
                "content_sha256": content_sha256,
                "status": "QUARANTINED",
                "cleaned_markdown": None,
                "minhash_signature": None,
            }
            return []
        if "INSERT INTO document_chunks" in normalized:
            assert params is not None
            (
                chunk_id,
                staging_id,
                doc_id,
                page_number,
                chunk_index,
                domain,
                profile,
                has_table,
                content,
                embedding,
            ) = params
            self._pool.chunk_rows.append(
                {
                    "chunk_id": chunk_id,
                    "staging_id": staging_id,
                    "doc_id": doc_id,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "domain": domain,
                    "profile": profile,
                    "has_table": has_table,
                    "content": content,
                    "embedding": embedding,
                }
            )
            return []
        return []

    async def execute(self, sql: str, params: tuple[Any, ...] | None = None) -> None:
        normalized = " ".join(sql.split())
        self._pool.executed_sql.append((normalized, params))
        self._rows = self._run_statement(normalized, params)
        self._result_sets = [self._rows]
        self._result_idx = 0

    async def executemany(
        self,
        sql: str,
        params_seq: Sequence[tuple[Any, ...]],
        *,
        returning: bool = False,
    ) -> None:
        normalized = " ".join(sql.split())
        self._pool.executed_sql.append((normalized, tuple(params_seq)))
        result_sets: list[list[tuple[Any, ...]]] = []
        for params in params_seq:
            rows = self._run_statement(normalized, params)
            if returning:
                result_sets.append(rows)
        self._result_sets = result_sets
        self._result_idx = 0
        self._rows = result_sets[0] if result_sets else []

    def nextset(self) -> bool | None:
        if self._result_idx + 1 < len(self._result_sets):
            self._result_idx += 1
            self._rows = self._result_sets[self._result_idx]
            return True
        self._rows = []
        return None

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    async def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class _InMemoryStagingConnection:
    def __init__(self, pool: _InMemoryStagingPool) -> None:
        self._pool = pool

    def cursor(self) -> _InMemoryStagingCursor:
        return _InMemoryStagingCursor(self._pool)

    async def commit(self) -> None:
        self._pool.commit_count += 1


class _InMemoryStagingPool:
    def __init__(self) -> None:
        self.staging_rows: dict[tuple[str, str, str, int], dict[str, Any]] = {}
        self.chunk_rows: list[dict[str, Any]] = []
        self.executed_sql: list[tuple[str, tuple[Any, ...] | None]] = []
        self.commit_count: int = 0

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_InMemoryStagingConnection]:
        yield _InMemoryStagingConnection(self)

    def seed_indexed_page(
        self,
        *,
        profile: ProfileName,
        domain: str,
        doc_id: str,
        page_number: int,
        markdown: str,
    ) -> None:
        normalized = markdown.strip()
        self.staging_rows[(profile.value, domain, doc_id, page_number)] = {
            "staging_id": StagingId(uuid4()),
            "doc_id": doc_id,
            "page_number": page_number,
            "domain": domain,
            "profile": profile.value,
            "file_sha256": str(compute_sha256(f"{doc_id}-v1".encode())),
            "content_sha256": str(compute_sha256(normalized.encode("utf-8"))),
            "status": "INDEXED",
            "cleaned_markdown": normalized,
            "minhash_signature": serialize_minhash(build_minhash(normalized)),
        }

    def hydration_queries(self) -> list[tuple[str, tuple[Any, ...] | None]]:
        return [
            entry
            for entry in self.executed_sql
            if "SELECT" in entry[0]
            and "FROM doc_staging" in entry[0]
            and "status = 'INDEXED'" in entry[0]
        ]


class _MapPdfExtractor:
    def __init__(self, pages_by_doc: dict[str, list[ExtractedRawPage]]) -> None:
        self._pages_by_doc = pages_by_doc

    async def extract_pages(self, source: PdfSource) -> list[ExtractedRawPage]:
        return list(self._pages_by_doc[str(source.doc_id)])


class TestLazyDomainDedupHydrationAndEviction:
    async def test_ensure_ready_runs_ddl_only_without_querying_doc_staging(self) -> None:
        pool = _InMemoryStagingPool()
        pool.seed_indexed_page(
            profile=ProfileName.V3_HARDENED,
            domain="finance",
            doc_id="existing_doc",
            page_number=1,
            markdown="Consolidated revenue for fiscal year 2024 totaled fifty million dollars.",
        )
        corpus = Corpus(pool, _FakeEmbedProvider())

        await corpus.ensure_ready()

        assert len(pool.executed_sql) == 1
        assert "CREATE TABLE" in pool.executed_sql[0][0]
        assert not any(
            "SELECT" in sql and "FROM doc_staging" in sql for sql, _ in pool.executed_sql
        )

    async def test_ingest_hydrates_target_domain_once_and_evicts_only_reingested_doc(self) -> None:
        other_text = (
            "Consolidated statements of cash flows for the fiscal year ended December 31, 2024. "
            "Operating activities provided twenty four million dollars in net cash inflows."
        )
        doc_a_page_1 = (
            "Quarterly segment breakdown of enterprise cloud subscriptions and renewals. "
            "Annual recurring revenue expanded eighteen percent across North America."
        )
        doc_a_page_2_revised = (
            "Revised guidance for capital expenditure allocations across data center regions. "
            "Infrastructure investments focus on high density compute clusters."
        )

        pool = _InMemoryStagingPool()
        pool.seed_indexed_page(
            profile=ProfileName.V3_HARDENED,
            domain="finance",
            doc_id="doc_other",
            page_number=1,
            markdown=other_text,
        )
        pool.seed_indexed_page(
            profile=ProfileName.V3_HARDENED,
            domain="legal",
            doc_id="doc_legal",
            page_number=1,
            markdown="Master services agreement indemnification clause and governing law terms.",
        )

        pages_by_doc: dict[str, list[ExtractedRawPage]] = {
            "doc_a": [
                ExtractedRawPage(page_number=1, markdown=doc_a_page_1, parser_used="docling"),
                ExtractedRawPage(page_number=2, markdown=other_text, parser_used="docling"),
            ]
        }
        corpus = Corpus(
            pool,
            _FakeEmbedProvider(),
            extractor=_MapPdfExtractor(pages_by_doc),
        )
        source_v1 = PdfSource(
            doc_id=DocId("doc_a"),
            domain=DomainId("finance"),
            raw_bytes=b"%PDF-1.4 doc-a-v1",
        )

        first = await corpus.ingest([source_v1])
        assert first.documents[0].indexed_pages == 1
        assert first.documents[0].quarantined_pages == 1
        assert first.documents[0].quarantine_breakdown == {QuarantineReason.EXACT_DUPLICATE: 1}
        assert len(pool.hydration_queries()) == 1
        assert pool.hydration_queries()[0][1] == (ProfileName.V3_HARDENED.value, "finance")

        pages_by_doc["doc_a"] = [
            ExtractedRawPage(page_number=1, markdown=doc_a_page_1, parser_used="docling"),
            ExtractedRawPage(page_number=2, markdown=other_text, parser_used="docling"),
            ExtractedRawPage(
                page_number=3,
                markdown=other_text + " Note 1.",
                parser_used="docling",
            ),
        ]
        forced = await corpus.ingest([source_v1], force_reingest=True)
        assert forced.documents[0].indexed_pages == 1
        assert forced.documents[0].quarantined_pages == 2
        assert forced.documents[0].quarantine_breakdown == {
            QuarantineReason.EXACT_DUPLICATE: 1,
            QuarantineReason.NEAR_DUPLICATE: 1,
        }
        assert len(pool.hydration_queries()) == 1

        pages_by_doc["doc_a"] = [
            ExtractedRawPage(page_number=1, markdown=doc_a_page_1, parser_used="docling"),
            ExtractedRawPage(page_number=2, markdown=doc_a_page_2_revised, parser_used="docling"),
        ]
        source_v2 = PdfSource(
            doc_id=DocId("doc_a"),
            domain=DomainId("finance"),
            raw_bytes=b"%PDF-1.4 doc-a-v2",
        )
        revised = await corpus.ingest([source_v2])
        assert revised.documents[0].indexed_pages == 2
        assert revised.documents[0].quarantined_pages == 0
        assert len(pool.hydration_queries()) == 1


class TestDynamicRetrievalSqlBuilders:
    def test_hybrid_sql_omits_shared_filtered_cte_and_nullable_predicates(self) -> None:
        sql, params = build_hybrid_retrieval_sql(
            profile=ProfileName.V3_HARDENED,
            filters=SearchFilter(domain=DomainId("finance"), has_table=True),
            vec_literal="[0.1,0.2]",
            lexical_query="cloud | margin",
            candidate_k=24,
            rrf_k=60,
            sql_limit=48,
        )
        assert "WITH filtered AS" not in sql
        assert "IS NULL OR" not in sql
        assert "embedding::halfvec(1536) <=> %s::halfvec(1536)" in sql
        assert "1.0 - (dc.embedding <=> %s::vector) AS dense_similarity" in sql
        assert "domain = %s" in sql
        assert "has_table = %s" in sql
        assert "doc_id = %s" not in sql
        assert sql.count("%s") == len(params)

    def test_hybrid_sql_skips_lexical_cte_when_tsquery_is_empty(self) -> None:
        sql, params = build_hybrid_retrieval_sql(
            profile=ProfileName.V3_HARDENED,
            filters=SearchFilter(domain=DomainId("finance")),
            vec_literal="[0.1,0.2]",
            lexical_query="",
            candidate_k=24,
            rrf_k=60,
            sql_limit=48,
        )
        assert "lexical AS" not in sql
        assert "to_tsquery" not in sql
        assert "embedding::halfvec(1536) <=> %s::halfvec(1536)" in sql
        assert sql.count("%s") == len(params)

    def test_dense_sql_uses_halfvec_index_and_dynamic_filters(self) -> None:
        sql, params = build_dense_retrieval_sql(
            profile=ProfileName.V1_NAIVE,
            filters=SearchFilter(domain=DomainId("finance"), doc_id=DocId("10k")),
            vec_literal="[0.1,0.2]",
            sql_limit=8,
        )
        assert "IS NULL OR" not in sql
        assert "embedding::halfvec(1536) <=> %s::halfvec(1536)" in sql
        assert "1.0 - (dc.embedding <=> %s::vector) AS dense_similarity" in sql
        assert "domain = %s" in sql
        assert "doc_id = %s" in sql
        assert "has_table = %s" not in sql
        assert sql.count("%s") == len(params)


class TestDoclingExtractorAndParseCacheHardening:
    async def test_missing_docling_raises_parser_unavailable_and_corpus_propagates(self) -> None:
        def _missing_docling_factory() -> Any:
            raise ModuleNotFoundError("No module named 'docling'")

        extractor = _DoclingWithFallbackExtractor(
            allow_fallback=False,
            converter_factory=_missing_docling_factory,
        )
        source = _sample_source()

        with pytest.raises(ParserUnavailableError, match="uv sync --frozen --extra docling"):
            await extractor.extract_pages(source)

        pool = _InMemoryStagingPool()
        corpus = Corpus(pool, _FakeEmbedProvider(), extractor=extractor)
        with pytest.raises(ParserUnavailableError):
            await corpus.ingest([source])
        assert pool.staging_rows == {}

    async def test_missing_docling_preserves_existing_staging_on_revised_bytes(self) -> None:
        def _missing_docling_factory() -> Any:
            raise ModuleNotFoundError("No module named 'docling'")

        pool = _InMemoryStagingPool()
        pool.seed_indexed_page(
            profile=ProfileName.V3_HARDENED,
            domain="finance",
            doc_id="10k_2024",
            page_number=1,
            markdown="Quarterly revenue report detailing cloud growth across enterprise accounts.",
        )
        existing_row = dict(pool.staging_rows)
        extractor = _DoclingWithFallbackExtractor(
            allow_fallback=False,
            converter_factory=_missing_docling_factory,
        )
        corpus = Corpus(pool, _FakeEmbedProvider(), extractor=extractor)

        with pytest.raises(ParserUnavailableError):
            await corpus.ingest([_sample_source()])

        assert pool.staging_rows == existing_row

    async def test_allow_fallback_uses_pymupdf_when_docling_missing(self) -> None:
        def _missing_docling_factory() -> Any:
            raise ModuleNotFoundError("No module named 'docling'")

        class _FallbackStubExtractor(_DoclingWithFallbackExtractor):
            def _extract_with_pymupdf_pdfplumber(
                self, source: PdfSource
            ) -> list[ExtractedRawPage]:
                _ = source
                return [
                    ExtractedRawPage(
                        page_number=1,
                        markdown="Fallback extracted financial prose exceeding forty characters.",
                        parser_used="pymupdf_pdfplumber",
                    )
                ]

        extractor = _FallbackStubExtractor(
            allow_fallback=True,
            converter_factory=_missing_docling_factory,
        )
        pages = await extractor.extract_pages(_sample_source())

        assert [page.parser_used for page in pages] == ["pymupdf_pdfplumber"]

    async def test_conversion_import_error_is_quarantined_without_aborting_batch(self) -> None:
        class _ImportFailingConverter:
            def convert(self, stream: Any) -> Any:
                _ = stream
                raise ImportError("No module named 'docling_ocr_backend'")

        extractor = _DoclingWithFallbackExtractor(
            allow_fallback=False,
            converter_factory=_ImportFailingConverter,
        )
        pool = _InMemoryStagingPool()
        corpus = Corpus(pool, _FakeEmbedProvider(), extractor=extractor)
        report = await corpus.ingest([_sample_source()], continue_on_error=True)

        assert report.failed_documents == 0
        assert report.documents[0].quarantined_pages == 1
        assert report.documents[0].quarantine_breakdown == {
            QuarantineReason.UNPARSEABLE_CONTAINER: 1
        }

    async def test_docling_converter_instance_is_reused_across_documents(self) -> None:
        factory_calls = 0
        convert_calls = 0

        class _FakeDoc:
            def __init__(self, label: str) -> None:
                self.pages = {1: object(), 2: object()}
                self._label = label

            def export_to_markdown(self, *, page_no: int) -> str:
                return f"# {self._label} page {page_no} with sufficient financial prose content."

        class _FakeResult:
            def __init__(self, label: str) -> None:
                self.document = _FakeDoc(label)

        class _FakeConverter:
            def convert(self, stream: Any) -> _FakeResult:
                nonlocal convert_calls
                _ = stream
                convert_calls += 1
                return _FakeResult(f"doc-{convert_calls}")

        def _factory() -> _FakeConverter:
            nonlocal factory_calls
            factory_calls += 1
            return _FakeConverter()

        extractor = _DoclingWithFallbackExtractor(allow_fallback=False, converter_factory=_factory)
        src_a = PdfSource(doc_id=DocId("doc_a"), domain=DomainId("finance"), raw_bytes=b"%PDF-a")
        src_b = PdfSource(doc_id=DocId("doc_b"), domain=DomainId("finance"), raw_bytes=b"%PDF-b")

        pages_a = await extractor.extract_pages(src_a)
        pages_b = await extractor.extract_pages(src_b)

        assert factory_calls == 1
        assert convert_calls == 2
        assert [p.parser_used for p in pages_a] == ["docling", "docling"]
        assert [p.parser_used for p in pages_b] == ["docling", "docling"]

    async def test_disk_cache_skips_writing_fallback_and_ignores_poisoned_entries(
        self, tmp_path: Path
    ) -> None:
        cache_dir = tmp_path / "parse_cache"
        source = _sample_source()
        file_sha = compute_sha256(source.raw_bytes)
        cache_file = cache_dir / f"{file_sha}.json"

        fallback_calls = 0

        class _FallbackExtractor:
            async def extract_pages(self, source: PdfSource) -> list[ExtractedRawPage]:
                nonlocal fallback_calls
                _ = source
                fallback_calls += 1
                return [
                    ExtractedRawPage(
                        page_number=1,
                        markdown="Fallback extracted financial text exceeding forty characters.",
                        parser_used="pymupdf_pdfplumber",
                    )
                ]

        cached_fallback = DiskCachedPdfExtractor(
            cache_dir, inner=_FallbackExtractor(), allow_fallback=True
        )
        await cached_fallback.extract_pages(source)
        await cached_fallback.extract_pages(source)
        assert fallback_calls == 2
        assert not cache_file.exists()

        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {
                    "version": 1,
                    "doc_id": str(source.doc_id),
                    "file_sha256": str(file_sha),
                    "pages": [
                        {
                            "page_number": 1,
                            "markdown": "Poisoned fallback cache content.",
                            "parser_used": "pymupdf_pdfplumber",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        docling_calls = 0

        class _CanonicalDoclingExtractor:
            async def extract_pages(self, source: PdfSource) -> list[ExtractedRawPage]:
                nonlocal docling_calls
                _ = source
                docling_calls += 1
                return [
                    ExtractedRawPage(
                        page_number=1,
                        markdown="# Canonical Docling Output",
                        parser_used="docling",
                    )
                ]

        strict_cache = DiskCachedPdfExtractor(
            cache_dir, inner=_CanonicalDoclingExtractor(), allow_fallback=False
        )
        first = await strict_cache.extract_pages(source)
        second = await strict_cache.extract_pages(source)
        assert docling_calls == 1
        assert first == second
        assert first[0].parser_used == "docling"
        assert first[0].markdown == "# Canonical Docling Output"

    async def test_ingest_report_populates_parser_breakdown(self) -> None:
        pool = _InMemoryStagingPool()
        pages_by_doc: dict[str, list[ExtractedRawPage]] = {
            "doc_1": [
                ExtractedRawPage(
                    page_number=1,
                    markdown="Quarterly revenue report detailing cloud growth across enterprise accounts.",
                    parser_used="docling",
                ),
                ExtractedRawPage(
                    page_number=2,
                    markdown="Balance sheet overview covering cash equivalents and short-term debt.",
                    parser_used="docling+vlm",
                ),
            ],
            "doc_2": [
                ExtractedRawPage(
                    page_number=1,
                    markdown="Cash flow summary describing capital expenditures and free cash flow.",
                    parser_used="docling",
                ),
            ],
        }
        corpus = Corpus(pool, _FakeEmbedProvider(), extractor=_MapPdfExtractor(pages_by_doc))
        sources = [
            PdfSource(doc_id=DocId("doc_1"), domain=DomainId("finance"), raw_bytes=b"%PDF-1"),
            PdfSource(doc_id=DocId("doc_2"), domain=DomainId("finance"), raw_bytes=b"%PDF-2"),
        ]

        report = await corpus.ingest(sources)
        assert report.documents[0].parser_breakdown == {"docling": 1, "docling+vlm": 1}
        assert report.documents[1].parser_breakdown == {"docling": 1}
        assert report.parser_breakdown == {"docling": 2, "docling+vlm": 1}


class TestStreamingIngestIsolationAndProgress:
    async def test_ingest_streams_generator_isolates_doc_errors_and_emits_progress(self) -> None:
        pool = _InMemoryStagingPool()
        pages_by_doc: dict[str, list[ExtractedRawPage]] = {
            "doc_ok_1": [
                ExtractedRawPage(
                    page_number=1,
                    markdown="Quarterly revenue report detailing cloud growth across enterprise accounts.",
                    parser_used="docling",
                )
            ],
            "doc_boom": [
                ExtractedRawPage(
                    page_number=1,
                    markdown="Balance sheet overview covering cash equivalents and short-term debt.",
                    parser_used="docling",
                )
            ],
            "doc_ok_2": [
                ExtractedRawPage(
                    page_number=1,
                    markdown="Cash flow summary describing capital expenditures and free cash flow.",
                    parser_used="docling",
                )
            ],
        }

        class _FlakyEmbedProvider(_FakeEmbedProvider):
            async def embed(self, texts: Sequence[str], *, purpose: EmbedPurpose) -> list[Vector]:
                if any("Balance sheet" in t for t in texts):
                    raise RuntimeError("transient embedding failure")
                return await super().embed(texts, purpose=purpose)

        corpus = Corpus(pool, _FlakyEmbedProvider(), extractor=_MapPdfExtractor(pages_by_doc))
        yielded: list[str] = []

        def _gen_sources() -> Any:
            for doc_id, raw in (
                ("doc_ok_1", b"%PDF-ok-1"),
                ("doc_boom", b"%PDF-boom"),
                ("doc_ok_2", b"%PDF-ok-2"),
            ):
                yielded.append(doc_id)
                yield PdfSource(doc_id=DocId(doc_id), domain=DomainId("finance"), raw_bytes=raw)

        progress_lines: list[str] = []
        report = await corpus.ingest(
            _gen_sources(),
            continue_on_error=True,
            total_documents=3,
            on_progress=progress_lines.append,
        )

        assert yielded == ["doc_ok_1", "doc_boom", "doc_ok_2"]
        assert len(report.documents) == 3
        assert report.total_indexed_pages == 2
        assert report.failed_documents == 1
        assert report.documents[0].error is None
        assert report.documents[1].error == "RuntimeError: transient embedding failure"
        assert report.documents[2].error is None
        assert len(progress_lines) == 3
        assert progress_lines[0].startswith("[1/3] doc_ok_1 indexed=1 quarantined=0")
        assert "eta=" in progress_lines[0]
        assert "[2/3] doc_boom failed (RuntimeError: transient embedding failure)" in progress_lines[1]
        assert "failed=1" in progress_lines[2]

        # Without total_documents on a generator, progress uses [done] without eta=
        progress_no_total: list[str] = []
        single_gen = (
            PdfSource(doc_id=DocId("doc_ok_1"), domain=DomainId("finance"), raw_bytes=b"%PDF-ok-1")
            for _ in range(1)
        )
        skipped_report = await corpus.ingest(single_gen, on_progress=progress_no_total.append)
        assert skipped_report.documents[0].skipped_idempotent is True
        assert progress_no_total[0].startswith("[1] doc_ok_1 skipped")
        assert "eta=" not in progress_no_total[0]

    async def test_ingest_advances_source_iterator_off_event_loop_thread(self) -> None:
        main_thread = threading.get_ident()
        iterator_threads: list[int] = []
        pages_by_doc = {
            "doc_offload": [
                ExtractedRawPage(
                    page_number=1,
                    markdown="Quarterly revenue report detailing cloud growth across enterprise accounts.",
                    parser_used="docling",
                )
            ]
        }

        def _gen_sources() -> Any:
            iterator_threads.append(threading.get_ident())
            yield PdfSource(
                doc_id=DocId("doc_offload"),
                domain=DomainId("finance"),
                raw_bytes=b"%PDF-offload",
            )

        corpus = Corpus(
            _InMemoryStagingPool(),
            _FakeEmbedProvider(),
            extractor=_MapPdfExtractor(pages_by_doc),
        )
        report = await corpus.ingest(_gen_sources())

        assert report.total_indexed_pages == 1
        assert iterator_threads
        assert iterator_threads[0] != main_thread

    async def test_failed_document_reports_partially_indexed_pages(self) -> None:
        pool = _InMemoryStagingPool()
        pages_by_doc = {
            "doc_partial": [
                ExtractedRawPage(
                    page_number=1,
                    markdown="Quarterly revenue report detailing cloud growth across enterprise accounts.",
                    parser_used="docling",
                ),
                ExtractedRawPage(
                    page_number=2,
                    markdown="Balance sheet overview covering cash equivalents and short-term debt.",
                    parser_used="docling",
                ),
            ]
        }

        class _FailAfterFirstPersist(Corpus):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self._persist_calls = 0

            async def _persist_indexed_batch(
                self,
                batch: Sequence[_IndexedPageWrite],
            ) -> list[StagingId]:
                self._persist_calls += 1
                if self._persist_calls > 1:
                    raise RuntimeError("persist failed mid-document")
                return await super()._persist_indexed_batch(batch)

        corpus = _FailAfterFirstPersist(
            pool,
            _FakeEmbedProvider(),
            extractor=_MapPdfExtractor(pages_by_doc),
            persist_batch_pages=1,
        )
        report = await corpus.ingest(
            [
                PdfSource(
                    doc_id=DocId("doc_partial"),
                    domain=DomainId("finance"),
                    raw_bytes=b"%PDF-persist",
                )
            ],
            continue_on_error=True,
        )

        status = report.documents[0]
        assert status.error == "RuntimeError: persist failed mid-document"
        assert status.indexed_pages == 1
        assert status.chunks_written == 1
        assert status.quarantined_pages == 0
        assert status.parser_breakdown == {"docling": 2}
        assert report.total_indexed_pages == 1

    async def test_failed_document_reports_partial_quarantine_counts(self) -> None:
        pool = _InMemoryStagingPool()
        duplicate_markdown = (
            "Quarterly revenue report detailing cloud growth across enterprise accounts."
        )
        unique_markdown = (
            "Balance sheet overview covering cash equivalents and short-term debt."
        )
        pool.seed_indexed_page(
            profile=ProfileName.V3_HARDENED,
            domain="finance",
            doc_id="doc_other",
            page_number=1,
            markdown=duplicate_markdown,
        )
        pages_by_doc = {
            "doc_partial": [
                ExtractedRawPage(
                    page_number=1,
                    markdown=duplicate_markdown,
                    parser_used="docling",
                ),
                ExtractedRawPage(
                    page_number=2,
                    markdown=unique_markdown,
                    parser_used="docling",
                ),
            ]
        }

        class _FailingEmbedProvider(_FakeEmbedProvider):
            async def embed(self, texts: Sequence[str], *, purpose: EmbedPurpose) -> list[Vector]:
                _ = (texts, purpose)
                raise RuntimeError("embed endpoint unavailable")

        corpus = Corpus(
            pool,
            _FailingEmbedProvider(),
            extractor=_MapPdfExtractor(pages_by_doc),
        )
        report = await corpus.ingest(
            [
                PdfSource(
                    doc_id=DocId("doc_partial"),
                    domain=DomainId("finance"),
                    raw_bytes=b"%PDF-quarantine",
                )
            ],
            continue_on_error=True,
        )

        status = report.documents[0]
        assert status.error == "RuntimeError: embed endpoint unavailable"
        assert status.indexed_pages == 0
        assert status.quarantined_pages == 1
        assert status.quarantine_breakdown == {QuarantineReason.EXACT_DUPLICATE: 1}
        assert status.parser_breakdown == {"docling": 2}

    async def test_ingest_isolates_lazy_pdf_read_failures(self) -> None:
        pages_by_doc = {
            "doc_ok": [
                ExtractedRawPage(
                    page_number=1,
                    markdown=(
                        "Quarterly revenue report detailing cloud growth across enterprise accounts."
                    ),
                    parser_used="docling",
                )
            ]
        }
        corpus = Corpus(
            _InMemoryStagingPool(),
            _FakeEmbedProvider(),
            extractor=_MapPdfExtractor(pages_by_doc),
        )
        unreadable = PdfReadFailure(
            doc_id=DocId("doc_missing"),
            cause=FileNotFoundError("gone.pdf"),
        )
        readable = PdfSource(
            doc_id=DocId("doc_ok"),
            domain=DomainId("finance"),
            raw_bytes=b"%PDF-ok",
        )
        progress_lines: list[str] = []

        report = await corpus.ingest(
            [unreadable, readable],
            continue_on_error=True,
            total_documents=2,
            on_progress=progress_lines.append,
        )

        assert report.failed_documents == 1
        assert report.documents[0].doc_id == DocId("doc_missing")
        assert report.documents[0].error == "FileNotFoundError: gone.pdf"
        assert report.documents[1].indexed_pages == 1
        assert "doc_missing failed (FileNotFoundError: gone.pdf)" in progress_lines[0]

        with pytest.raises(FileNotFoundError):
            await corpus.ingest([unreadable], continue_on_error=False)

    async def test_continue_on_error_still_propagates_parser_unavailable(self) -> None:
        def _missing_docling_factory() -> Any:
            raise ModuleNotFoundError("No module named 'docling'")

        extractor = _DoclingWithFallbackExtractor(
            allow_fallback=False,
            converter_factory=_missing_docling_factory,
        )
        corpus = Corpus(_InMemoryStagingPool(), _FakeEmbedProvider(), extractor=extractor)

        with pytest.raises(ParserUnavailableError):
            await corpus.ingest([_sample_source()], continue_on_error=True)

    async def test_batched_indexed_persistence_commits_in_batches_and_registers_dedup(
        self,
    ) -> None:
        pool = _InMemoryStagingPool()
        page_texts = [
            f"Financial segment {idx} reported distinct operating cash flows and capital expenditure metrics."
            for idx in range(1, 6)
        ]
        pages_by_doc = {
            "doc_batch": [
                ExtractedRawPage(page_number=idx, markdown=text, parser_used="docling")
                for idx, text in enumerate(page_texts, start=1)
            ],
            "doc_dups": [
                ExtractedRawPage(page_number=1, markdown=page_texts[0], parser_used="docling"),
                ExtractedRawPage(page_number=2, markdown=page_texts[4], parser_used="docling"),
            ],
        }
        corpus = Corpus(
            pool,
            _FakeEmbedProvider(),
            extractor=_MapPdfExtractor(pages_by_doc),
            persist_batch_pages=3,
        )

        report = await corpus.ingest(
            [
                PdfSource(
                    doc_id=DocId("doc_batch"),
                    domain=DomainId("finance"),
                    raw_bytes=b"%PDF-batch-1",
                )
            ]
        )

        assert report.total_indexed_pages == 5
        assert report.documents[0].chunks_written == 5
        assert len(pool.staging_rows) == 5
        assert len(pool.chunk_rows) == 5
        assert pool.commit_count == 2

        dup_report = await corpus.ingest(
            [
                PdfSource(
                    doc_id=DocId("doc_dups"),
                    domain=DomainId("finance"),
                    raw_bytes=b"%PDF-batch-2",
                )
            ]
        )
        assert dup_report.total_indexed_pages == 0
        assert dup_report.total_quarantined_pages == 2
        assert dup_report.documents[0].quarantine_breakdown == {
            QuarantineReason.EXACT_DUPLICATE: 2
        }
        assert pool.commit_count == 3

    async def test_batched_quarantine_persistence_commits_multiple_pages_in_one_transaction(
        self,
    ) -> None:
        pool = _InMemoryStagingPool()
        pages_by_doc = {
            "doc_quarantined": [
                ExtractedRawPage(page_number=1, markdown="short", parser_used="docling"),
                ExtractedRawPage(page_number=2, markdown="   ", parser_used="docling"),
                ExtractedRawPage(page_number=3, markdown="tiny", parser_used="docling"),
            ]
        }
        corpus = Corpus(
            pool,
            _FakeEmbedProvider(),
            extractor=_MapPdfExtractor(pages_by_doc),
        )

        report = await corpus.ingest(
            [
                PdfSource(
                    doc_id=DocId("doc_quarantined"),
                    domain=DomainId("finance"),
                    raw_bytes=b"%PDF-quarantine-batch",
                )
            ]
        )

        assert report.total_indexed_pages == 0
        assert report.total_quarantined_pages == 3
        assert len(pool.staging_rows) == 3
        assert pool.commit_count == 1


def _picklable_preparse_stub(
    pdf_path_str: str,
    cache_dir_str: str,
    force: bool,
) -> PreparseDocumentResult:
    pdf_path = Path(pdf_path_str)
    cache_dir = Path(cache_dir_str)
    doc_id = DocId(pdf_path.stem)
    if pdf_path.stem == "missing_docling":
        raise ParserUnavailableError("Docling is not installed.")
    if pdf_path.stem == "broken_doc":
        return PreparseDocumentResult(
            doc_id=doc_id,
            source_path=pdf_path_str,
            status="failed",
            error="ValueError: corrupt PDF container",
        )
    raw = pdf_path.read_bytes()
    file_sha = compute_sha256(raw)
    cache = DiskCachedPdfExtractor(cache_dir, allow_fallback=False)
    cache_path = cache._cache_path(file_sha)
    if not force and cache._load_cached(cache_path) is not None:
        return PreparseDocumentResult(
            doc_id=doc_id,
            source_path=pdf_path_str,
            status="cached",
            file_sha256=file_sha,
            page_count=2,
        )
    pages = [
        ExtractedRawPage(page_number=1, markdown=f"Page 1 of {doc_id}", parser_used="docling"),
        ExtractedRawPage(page_number=2, markdown=f"Page 2 of {doc_id}", parser_used="docling"),
    ]
    cache._write_cached(cache_path, doc_id=doc_id, file_sha256=file_sha, pages=pages)
    return PreparseDocumentResult(
        doc_id=doc_id,
        source_path=pdf_path_str,
        status="parsed",
        file_sha256=file_sha,
        page_count=len(pages),
    )


def _picklable_two_pass_stub(
    pdf_path_str: str,
    config: _PreparsePassConfig,
) -> _PreparsePassOutcome:
    pdf_path = Path(pdf_path_str)
    cache_dir = Path(config.cache_dir_str)
    doc_id = DocId(pdf_path.stem)
    raw = pdf_path.read_bytes()
    file_sha = compute_sha256(raw)

    if pdf_path.stem.startswith("scanned_") and not config.do_ocr:
        pages = [
            ExtractedRawPage(page_number=1, markdown="<!-- image -->", parser_used="docling"),
            ExtractedRawPage(page_number=2, markdown="", parser_used="docling"),
        ]
        if config.defer_sparse_to_ocr and _is_sparse_document(pages):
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
    else:
        tag = f"ocr(b={config.batch_size})" if config.do_ocr else f"digital(b={config.batch_size})"
        pages = [
            ExtractedRawPage(
                page_number=1,
                markdown=f"{tag} page 1 content for {doc_id} with sufficient text length.",
                parser_used="docling",
            ),
            ExtractedRawPage(
                page_number=2,
                markdown=f"{tag} page 2 content for {doc_id} with sufficient text length.",
                parser_used="docling",
            ),
        ]

    cache = DiskCachedPdfExtractor(cache_dir, allow_fallback=False)
    cache._write_cached(cache._cache_path(file_sha), doc_id=doc_id, file_sha256=file_sha, pages=pages)
    return _PreparsePassOutcome(
        result=PreparseDocumentResult(
            doc_id=doc_id,
            source_path=pdf_path_str,
            status="parsed",
            file_sha256=file_sha,
            page_count=len(pages),
            ocr_used=config.do_ocr,
        )
    )


class TestParallelPreparseAndHnswHelpers:
    def test_preparse_skips_cached_without_invoking_worker_and_preserves_order(
        self, tmp_path: Path
    ) -> None:
        cache_dir = tmp_path / "cache"
        pdf_a = tmp_path / "alpha.pdf"
        pdf_b = tmp_path / "beta.pdf"
        pdf_a.write_bytes(b"%PDF-alpha")
        pdf_b.write_bytes(b"%PDF-beta")

        cache = DiskCachedPdfExtractor(cache_dir, allow_fallback=False)
        sha_a = compute_sha256(pdf_a.read_bytes())
        cache._write_cached(
            cache._cache_path(sha_a),
            doc_id=DocId("alpha"),
            file_sha256=sha_a,
            pages=[ExtractedRawPage(page_number=1, markdown="Cached page", parser_used="docling")],
        )

        invoked: list[str] = []

        def _tracking_worker(
            pdf_path_str: str, cache_dir_str: str, force: bool
        ) -> PreparseDocumentResult:
            invoked.append(Path(pdf_path_str).stem)
            return _picklable_preparse_stub(pdf_path_str, cache_dir_str, force)

        report = preparse_pdfs(
            [pdf_a, pdf_b],
            cache_dir,
            workers=1,
            worker_fn=_tracking_worker,
        )

        assert invoked == ["beta"]
        assert [str(d.doc_id) for d in report.documents] == ["alpha", "beta"]
        assert report.cached_documents == 1
        assert report.parsed_documents == 1
        assert report.failed_documents == 0
        assert report.total_pages == 3

        invoked.clear()
        forced = preparse_pdfs(
            [pdf_a, pdf_b],
            cache_dir,
            workers=1,
            force=True,
            worker_fn=_tracking_worker,
        )
        assert invoked == ["alpha", "beta"]
        assert forced.parsed_documents == 2
        assert forced.cached_documents == 0

    def test_preparse_process_pool_spawn_preserves_order_and_populates_cache(
        self, tmp_path: Path
    ) -> None:
        cache_dir = tmp_path / "cache"
        pdfs = []
        for name in ("doc_c", "doc_a", "doc_b"):
            p = tmp_path / f"{name}.pdf"
            p.write_bytes(f"%PDF-{name}".encode())
            pdfs.append(p)

        progress_lines: list[str] = []
        report = preparse_pdfs(
            pdfs,
            cache_dir,
            workers=2,
            on_progress=progress_lines.append,
            worker_fn=_picklable_preparse_stub,
        )

        assert [str(d.doc_id) for d in report.documents] == ["doc_c", "doc_a", "doc_b"]
        assert report.parsed_documents == 3
        assert report.failed_documents == 0
        assert report.total_pages == 6
        assert len(progress_lines) == 3

        cache = DiskCachedPdfExtractor(cache_dir, allow_fallback=False)
        for p in pdfs:
            cached = cache._load_cached(cache._cache_path(compute_sha256(p.read_bytes())))
            assert cached is not None
            assert len(cached) == 2

    def test_preparse_error_isolation_fail_fast_and_parser_unavailable(
        self, tmp_path: Path
    ) -> None:
        cache_dir = tmp_path / "cache"
        broken = tmp_path / "broken_doc.pdf"
        good = tmp_path / "good_doc.pdf"
        missing_docling = tmp_path / "missing_docling.pdf"
        broken.write_bytes(b"%PDF-broken")
        good.write_bytes(b"%PDF-good")
        missing_docling.write_bytes(b"%PDF-docling")

        isolated = preparse_pdfs(
            [broken, good],
            cache_dir,
            workers=2,
            continue_on_error=True,
            worker_fn=_picklable_preparse_stub,
        )
        assert isolated.failed_documents == 1
        assert isolated.parsed_documents == 1
        assert isolated.documents[0].status == "failed"
        assert isolated.documents[0].error == "ValueError: corrupt PDF container"
        assert isolated.documents[1].status == "parsed"

        with pytest.raises(RuntimeError, match="Failed to preparse broken_doc"):
            preparse_pdfs(
                [broken, good],
                cache_dir,
                workers=1,
                force=True,
                continue_on_error=False,
                worker_fn=_picklable_preparse_stub,
            )

        with pytest.raises(ParserUnavailableError, match="Docling is not installed"):
            preparse_pdfs(
                [missing_docling, good],
                cache_dir,
                workers=2,
                force=True,
                continue_on_error=True,
                worker_fn=_picklable_preparse_stub,
            )

    def test_preparse_two_pass_auto_ocr_defers_only_scanned_pdfs_and_respects_modes(
        self, tmp_path: Path
    ) -> None:
        digital = tmp_path / "digital_report.pdf"
        scanned = tmp_path / "scanned_filing.pdf"
        digital.write_bytes(b"%PDF-digital")
        scanned.write_bytes(b"%PDF-scanned")

        # 1. AUTO mode: digital parsed in Pass 1 (do_ocr=False), scanned deferred to Pass 2 (do_ocr=True)
        cache_auto = tmp_path / "cache_auto"
        progress_auto: list[str] = []
        report_auto = preparse_pdfs(
            [digital, scanned],
            cache_auto,
            workers=2,
            ocr_mode=DoclingOcrMode.AUTO,
            batch_size=16,
            on_progress=progress_auto.append,
            pass_worker_fn=_picklable_two_pass_stub,
        )
        assert report_auto.ocr_mode == DoclingOcrMode.AUTO
        assert report_auto.batch_size == 16
        assert report_auto.parsed_documents == 2
        assert report_auto.ocr_documents == 1
        assert [str(d.doc_id) for d in report_auto.documents] == [
            "digital_report",
            "scanned_filing",
        ]
        assert report_auto.documents[0].ocr_used is False
        assert report_auto.documents[1].ocr_used is True
        assert any("Pass 2 OCR" in line for line in progress_auto)
        assert any("(OCR)" in line for line in progress_auto)

        cache_reader = DiskCachedPdfExtractor(cache_auto, allow_fallback=False)
        digital_pages = cache_reader._load_cached(
            cache_reader._cache_path(compute_sha256(digital.read_bytes()))
        )
        scanned_pages = cache_reader._load_cached(
            cache_reader._cache_path(compute_sha256(scanned.read_bytes()))
        )
        assert digital_pages is not None and "digital(b=16)" in digital_pages[0].markdown
        assert scanned_pages is not None and "ocr(b=16)" in scanned_pages[0].markdown

        # 2. OFF mode: never runs OCR even on scanned PDFs
        cache_off = tmp_path / "cache_off"
        report_off = preparse_pdfs(
            [digital, scanned],
            cache_off,
            workers=1,
            ocr_mode=DoclingOcrMode.OFF,
            batch_size=8,
            pass_worker_fn=_picklable_two_pass_stub,
        )
        assert report_off.ocr_documents == 0
        assert all(not d.ocr_used for d in report_off.documents)

        # 3. ON mode: runs OCR in single pass for every PDF
        cache_on = tmp_path / "cache_on"
        report_on = preparse_pdfs(
            [digital, scanned],
            cache_on,
            workers=1,
            ocr_mode=DoclingOcrMode.ON,
            batch_size=12,
            pass_worker_fn=_picklable_two_pass_stub,
        )
        assert report_on.ocr_documents == 2
        assert all(d.ocr_used for d in report_on.documents)

    def test_is_sparse_document_threshold(self) -> None:
        dense = ExtractedRawPage(page_number=1, markdown="x" * 80, parser_used="docling")
        sparse = ExtractedRawPage(page_number=2, markdown="<!-- image -->", parser_used="docling")
        whitespace_padded = ExtractedRawPage(
            page_number=3,
            markdown="a" + ("   \n\t  " * 30) + "b",
            parser_used="docling",
        )
        assert _is_sparse_document([]) is False
        assert _is_sparse_document([dense, sparse]) is False  # exactly 50% -> not > 50%
        assert _is_sparse_document([sparse, sparse, dense]) is True  # 66.7% > 50%
        assert _is_sparse_document([whitespace_padded]) is True  # internal whitespace excluded

    def test_strip_hnsw_index_ddl_removes_only_hnsw_creation(self) -> None:
        schema_path = Path(__file__).resolve().parents[1] / "sql" / "schema.sql"
        raw_ddl = schema_path.read_text(encoding="utf-8")
        stripped = _strip_hnsw_index_ddl(raw_ddl)

        assert f"CREATE INDEX IF NOT EXISTS {HNSW_VECTOR_INDEX_NAME}" not in stripped
        assert "CREATE TABLE IF NOT EXISTS doc_staging" in stripped
        assert "CREATE TABLE IF NOT EXISTS document_chunks" in stripped
        assert "CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin" in stripped
        assert "CREATE INDEX IF NOT EXISTS idx_chunks_filter" in stripped

    @pytest.mark.parametrize("valid", ["256MB", "1GB", "512kB", "2TB", " 64MB "])
    def test_validate_maintenance_work_mem_accepts_valid_sizes(self, valid: str) -> None:
        assert validate_maintenance_work_mem(valid) == valid.strip()

    @pytest.mark.parametrize(
        "invalid",
        ["", "0MB", "-64MB", "512mb", "512MB; DROP TABLE document_chunks;", "1.5GB", "unlimited"],
    )
    def test_validate_maintenance_work_mem_rejects_invalid_values(self, invalid: str) -> None:
        with pytest.raises(ValueError, match="Invalid maintenance_work_mem"):
            validate_maintenance_work_mem(invalid)
