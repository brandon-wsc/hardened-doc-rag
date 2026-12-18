"""Unit tests proving core structural invariants without live DB or network calls."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from datasketch import MinHashLSH
from pydantic import ValidationError

from hardened_doc_rag.config import AppSettings
from hardened_doc_rag.corpus import (
    MINHASH_LSH_THRESHOLD,
    MINHASH_NUM_PERM,
    DiskCachedPdfExtractor,
    DiskCachedVisualDescriber,
    ExtractedRawPage,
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
)
from hardened_doc_rag.types import (
    PROFILES,
    ChunkId,
    Citation,
    CitedAnswer,
    CleanedPage,
    DocId,
    DomainId,
    GenerationPolicy,
    GroundedEvidence,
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
