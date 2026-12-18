"""Unit tests for the V1/V2/V3 A/B evaluation harness and `hardened-rag eval` CLI."""

from __future__ import annotations

import json
import pathlib
from collections.abc import AsyncIterator, Sequence
from typing import Any, cast
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from hardened_doc_rag.cli import app as cli_app
from hardened_doc_rag.cli import load_pdf_sources, parse_profile_list, parse_unidoc_dataset_spec
from hardened_doc_rag.config import AppSettings
from hardened_doc_rag.corpus import Corpus
from hardened_doc_rag.eval_harness import (
    SYNTHETIC_OOD_CASES,
    UNIDOC_DOMAINS,
    BenchmarkComparison,
    CaseAuditEntry,
    CaseEvalResult,
    EvalCase,
    JudgeVerdict,
    ModelProviderAnswerJudge,
    ProfileEvalMetrics,
    _parse_gt_image_paths,
    build_cross_domain_ood_cases,
    discover_domain_doc_ids,
    load_audit_manifest,
    load_eval_cases_from_jsonl,
    load_unidoc_bench,
    load_unidoc_bench_finance,
    percentile,
    render_comparison_markdown,
    run_ab_benchmark,
    stratify_cases_by_answer_type,
    write_case_diagnostics_jsonl,
)
from hardened_doc_rag.providers import make_judge_provider
from hardened_doc_rag.query_engine import QueryEngine
from hardened_doc_rag.types import (
    PROFILES,
    VECTOR_DIMENSIONS,
    ChatMessage,
    ChunkId,
    DocId,
    DomainId,
    EmbedPurpose,
    GenerationOptions,
    GroundedEvidence,
    ModelCompletionDone,
    ModelStreamChunk,
    ModelTextDelta,
    ProfileName,
    RefusalReason,
    RefusedRetrieval,
    RelevanceThresholds,
    RetrievalDecision,
    ScoredChunk,
    SearchFilter,
    Vector,
)


class _ProfileFakeCorpus:
    def __init__(self, profile_name: ProfileName, *, refuse_ood: bool) -> None:
        self.profile = PROFILES[profile_name]
        self._refuse_ood = refuse_ood
        self.seen_filters: list[SearchFilter] = []

    async def retrieve(
        self,
        query: str,
        *,
        filters: SearchFilter,
        top_k: int = 5,
    ) -> RetrievalDecision:
        self.seen_filters.append(filters)
        _ = top_k
        is_ood = "sourdough" in query.lower() or "world cup" in query.lower()
        if is_ood and self._refuse_ood:
            return RefusedRetrieval(
                query=query,
                reason=RefusalReason.BELOW_RELEVANCE_THRESHOLD,
                max_dense_similarity=0.10,
                max_bm25_score=0.0,
                top_rrf_score=0.0,
                thresholds=RelevanceThresholds(),
                candidates_inspected=(),
            )
        chunk = ScoredChunk(
            chunk_id=ChunkId(uuid4()),
            doc_id=DocId("fin_10k"),
            page_number=3,
            domain=DomainId("finance"),
            has_table=True,
            content="| Cloud | 31.4% |",
            dense_similarity=0.84,
            bm25_score=0.52,
            rrf_score=0.032,
        )
        return GroundedEvidence(
            query=query,
            chunks=(chunk,),
            max_dense_similarity=0.84,
            max_bm25_score=0.52,
            top_rrf_score=0.032,
            thresholds=RelevanceThresholds(),
        )


class _EvalProvider:
    def __init__(self, *, fail_first_once: bool = False) -> None:
        self._fail_first_once = fail_first_once
        self._failed_already = False

    @property
    def dimensions(self) -> int:
        return VECTOR_DIMENSIONS

    async def embed(self, texts: Sequence[str], *, purpose: EmbedPurpose) -> list[Vector]:
        _ = (texts, purpose)
        return []

    async def stream_structured(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any],
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[ModelStreamChunk]:
        _ = (messages, json_schema, options)
        if self._fail_first_once and not self._failed_already:
            self._failed_already = True
            bad = json.dumps(
                {
                    "answer": "Cloud margin was 31.4%.",
                    "citations": [{"doc_id": "fin_10k", "page_number": 99, "quote": "31.4%"}],
                    "confidence_note": None,
                }
            )
            yield ModelTextDelta(delta=bad)
            yield ModelCompletionDone(raw_json=bad, input_tokens=30, output_tokens=15)
            return

        good = json.dumps(
            {
                "answer": "Cloud segment operating margin was 31.4%.",
                "citations": [{"doc_id": "fin_10k", "page_number": 3, "quote": "| Cloud | 31.4% |"}],
                "confidence_note": None,
            }
        )
        yield ModelTextDelta(delta=good)
        yield ModelCompletionDone(raw_json=good, input_tokens=30, output_tokens=15)


class TestEvalHarness:
    def test_percentile_math(self) -> None:
        assert percentile([], 50.0) == 0.0
        assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50.0) == 30.0
        assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95.0) == 50.0

    def test_load_eval_cases_from_jsonl_and_errors(self, tmp_path: pathlib.Path) -> None:
        ds = tmp_path / "finance.jsonl"
        ds.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "case_id": "q1",
                            "query": "What was Cloud operating margin?",
                            "doc_id": "fin_10k",
                            "expected_pages": [3],
                        }
                    ),
                    json.dumps(
                        {
                            "case_id": "q2",
                            "query": "What was Enterprise margin?",
                            "expected_pages": [["fin_10k", 4]],
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        cases = load_eval_cases_from_jsonl(ds, include_synthetic_ood=True, limit=1)
        assert len(cases) == 1 + len(SYNTHETIC_OOD_CASES)
        assert cases[0].expected_pages == (("fin_10k", 3),)

        all_cases = load_eval_cases_from_jsonl(ds, include_synthetic_ood=False)
        assert len(all_cases) == 2
        assert all_cases[1].expected_pages == (("fin_10k", 4),)

        zero_cases = load_eval_cases_from_jsonl(ds, include_synthetic_ood=False, limit=0)
        assert zero_cases == []

        bad_ds = tmp_path / "bad.jsonl"
        bad_ds.write_text(json.dumps({"case_id": "no_q"}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="non-empty string 'query'"):
            load_eval_cases_from_jsonl(bad_ds)

        with pytest.raises(FileNotFoundError):
            load_eval_cases_from_jsonl(tmp_path / "missing.jsonl")

    async def test_ab_benchmark_compares_v1_vs_v3_and_renders_markdown(self) -> None:
        cases = [
            EvalCase(
                case_id="fin_1",
                query="What was Cloud operating margin?",
                doc_id=DocId("fin_10k"),
                expected_pages=(("fin_10k", 3),),
            ),
            EvalCase(
                case_id="ood_1",
                query="How do I bake sourdough bread?",
                is_out_of_domain=True,
            ),
        ]
        v1_engine = QueryEngine(
            cast(Corpus, _ProfileFakeCorpus(ProfileName.V1_NAIVE, refuse_ood=False)),
            _EvalProvider(fail_first_once=True),
        )
        v3_engine = QueryEngine(
            cast(Corpus, _ProfileFakeCorpus(ProfileName.V3_HARDENED, refuse_ood=True)),
            _EvalProvider(fail_first_once=True),
        )

        comparison = await run_ab_benchmark(
            cases,
            {
                ProfileName.V1_NAIVE: v1_engine,
                ProfileName.V3_HARDENED: v3_engine,
            },
            dataset_name="finance-smoke",
            top_k=5,
        )
        assert len(comparison.profiles) == 2
        v1, v3 = comparison.profiles
        # V1 has max_healing_retries=0 and no OOD refusal
        assert v1.ood_refusal_rate == 0.0
        assert v1.failed_validation_count == 1
        # V3 heals the first citation error and refuses OOD cleanly
        assert v3.page_recall_at_k == 1.0
        assert v3.citation_grounding_rate == 1.0
        assert v3.ood_refusal_rate == 1.0
        assert v3.total_healing_retries == 1
        assert v3.failed_validation_count == 0

        md = render_comparison_markdown(comparison)
        assert "| `v1_naive` |" in md
        assert "| `v3_hardened` |" in md
        assert "100.0%" in md

    async def test_corpus_wide_eval_clears_doc_id_filter(self) -> None:
        cases = [
            EvalCase(
                case_id="fin_1",
                query="What was Cloud operating margin?",
                doc_id=DocId("fin_10k"),
                expected_pages=(("fin_10k", 3),),
            ),
        ]
        corpus = _ProfileFakeCorpus(ProfileName.V3_HARDENED, refuse_ood=True)
        engine = QueryEngine(cast(Corpus, corpus), _EvalProvider())

        comparison = await run_ab_benchmark(
            cases,
            {ProfileName.V3_HARDENED: engine},
            dataset_name="finance-corpus-wide",
            top_k=5,
            corpus_wide=True,
        )
        assert corpus.seen_filters == [SearchFilter(domain=DomainId("finance"), doc_id=None)]
        assert comparison.corpus_wide is True
        assert "corpus-wide" in render_comparison_markdown(comparison)

    def test_parse_gt_image_paths_extracts_doc_and_page(self) -> None:
        paths = [
            "images/finance/6002966/6002966_page_0009.png",
            "images/finance/6002966/6002966_page_0010.png",
            "images/finance/6002966/6002966_page_0009.png",
        ]
        assert _parse_gt_image_paths(paths) == (("6002966", 9), ("6002966", 10))

    async def test_full_page_recall_requires_all_expected_pages(self) -> None:
        class _MultiPageFakeCorpus(_ProfileFakeCorpus):
            def __init__(self, returned_pages: tuple[int, ...]) -> None:
                super().__init__(ProfileName.V3_HARDENED, refuse_ood=True)
                self._returned_pages = returned_pages

            async def retrieve(
                self,
                query: str,
                *,
                filters: SearchFilter,
                top_k: int = 5,
            ) -> RetrievalDecision:
                self.seen_filters.append(filters)
                _ = top_k
                chunks = tuple(
                    ScoredChunk(
                        chunk_id=ChunkId(uuid4()),
                        doc_id=DocId("fin_10k"),
                        page_number=page,
                        domain=DomainId("finance"),
                        has_table=True,
                        content="| Cloud | 31.4% |",
                        dense_similarity=0.84,
                        bm25_score=0.52,
                        rrf_score=0.032,
                    )
                    for page in self._returned_pages
                )
                return GroundedEvidence(
                    query=query,
                    chunks=chunks,
                    max_dense_similarity=0.84,
                    max_bm25_score=0.52,
                    top_rrf_score=0.032,
                    thresholds=RelevanceThresholds(),
                )

        cases = [
            EvalCase(
                case_id="fin_multi",
                query="What was Cloud operating margin across pages 3 and 4?",
                doc_id=DocId("fin_10k"),
                expected_pages=(("fin_10k", 3), ("fin_10k", 4)),
            ),
        ]

        partial_engine = QueryEngine(
            cast(Corpus, _MultiPageFakeCorpus((3,))),
            _EvalProvider(),
        )
        partial_cmp = await run_ab_benchmark(
            cases,
            {ProfileName.V3_HARDENED: partial_engine},
            dataset_name="finance-multi-partial",
            top_k=5,
        )
        partial_metrics = partial_cmp.profiles[0]
        assert partial_metrics.page_recall_at_k == 1.0
        assert partial_metrics.full_page_recall_at_k == 0.0
        partial_md = render_comparison_markdown(partial_cmp)
        assert "Full-Page Recall@K" in partial_md
        assert "| 100.0% | 0.0% |" in partial_md

        full_engine = QueryEngine(
            cast(Corpus, _MultiPageFakeCorpus((3, 4))),
            _EvalProvider(),
        )
        full_cmp = await run_ab_benchmark(
            cases,
            {ProfileName.V3_HARDENED: full_engine},
            dataset_name="finance-multi-full",
            top_k=5,
        )
        full_metrics = full_cmp.profiles[0]
        assert full_metrics.page_recall_at_k == 1.0
        assert full_metrics.full_page_recall_at_k == 1.0
        assert "Full-Page Recall@K" in render_comparison_markdown(full_cmp)

    async def test_eval_with_answer_judge_and_concurrency(self) -> None:
        class _StaticJudge:
            async def grade(
                self,
                *,
                query: str,
                reference_answer: str,
                candidate_answer: str,
            ) -> JudgeVerdict:
                _ = (query, reference_answer)
                return JudgeVerdict(correct=("31.4%" in candidate_answer), rationale="matched figure")

        cases = [
            EvalCase(
                case_id="fin_1",
                query="What was Cloud operating margin?",
                doc_id=DocId("fin_10k"),
                expected_pages=(("fin_10k", 3),),
                reference_answer="Cloud operating margin was 31.4%.",
            ),
            EvalCase(
                case_id="ood_1",
                query="How do I bake sourdough bread?",
                is_out_of_domain=True,
            ),
        ]
        corpus = _ProfileFakeCorpus(ProfileName.V3_HARDENED, refuse_ood=True)
        engine = QueryEngine(cast(Corpus, corpus), _EvalProvider())

        comparison = await run_ab_benchmark(
            cases,
            {ProfileName.V3_HARDENED: engine},
            dataset_name="finance-judged",
            top_k=5,
            concurrency=2,
            judge=_StaticJudge(),
        )
        m = comparison.profiles[0]
        assert m.answer_correctness_rate == 1.0
        md = render_comparison_markdown(comparison)
        assert "Answer Correctness" in md
        assert "| 100.0% | 100.0% | 100.0% | 100.0% |" in md

    async def test_model_provider_answer_judge_parses_structured_verdict(self) -> None:
        class _JudgeProvider:
            @property
            def dimensions(self) -> int:
                return VECTOR_DIMENSIONS

            async def embed(self, texts: Sequence[str], *, purpose: EmbedPurpose) -> list[Vector]:
                _ = (texts, purpose)
                return []

            async def stream_structured(
                self,
                messages: Sequence[ChatMessage],
                *,
                json_schema: dict[str, Any],
                options: GenerationOptions | None = None,
            ) -> AsyncIterator[ModelStreamChunk]:
                _ = (messages, json_schema, options)
                raw = json.dumps({"correct": True, "rationale": "Exact numerical match."})
                yield ModelTextDelta(delta=raw)
                yield ModelCompletionDone(raw_json=raw, input_tokens=20, output_tokens=10)

        judge = ModelProviderAnswerJudge(_JudgeProvider())
        verdict = await judge.grade(
            query="What was margin?",
            reference_answer="31.4%",
            candidate_answer="Cloud margin was 31.4%.",
        )
        assert verdict.correct is True
        assert verdict.rationale == "Exact numerical match."

    async def test_case_diagnostics_capture_and_jsonl_roundtrip(
        self, tmp_path: pathlib.Path
    ) -> None:
        class _StaticJudge:
            async def grade(
                self,
                *,
                query: str,
                reference_answer: str,
                candidate_answer: str,
            ) -> JudgeVerdict:
                _ = (query, reference_answer)
                return JudgeVerdict(
                    correct=("31.4%" in candidate_answer),
                    rationale="matched figure",
                )

        cases = [
            EvalCase(
                case_id="fin_answered",
                query="What was Cloud operating margin?",
                doc_id=DocId("fin_10k"),
                expected_pages=(("fin_10k", 3),),
                reference_answer="Cloud operating margin was 31.4%.",
                answer_type="extractive",
                question_type="table",
            ),
            EvalCase(
                case_id="fin_refused",
                query="How does sourdough affect Q4 margin?",
                doc_id=DocId("fin_10k"),
                expected_pages=(("fin_10k", 4),),
                reference_answer="Not applicable to Q4 margin.",
                answer_type="abstractive",
                question_type="text",
                is_out_of_domain=False,
            ),
        ]
        corpus = _ProfileFakeCorpus(ProfileName.V3_HARDENED, refuse_ood=True)
        engine = QueryEngine(cast(Corpus, corpus), _EvalProvider())

        comparison = await run_ab_benchmark(
            cases,
            {ProfileName.V3_HARDENED: engine},
            dataset_name="finance-diag",
            top_k=5,
            judge=_StaticJudge(),
        )
        answered, refused = comparison.profiles[0].results

        assert answered.outcome_kind == "answered"
        assert answered.answer_type == "extractive"
        assert answered.question_type == "table"
        assert answered.query == "What was Cloud operating margin?"
        assert answered.expected_pages == (("fin_10k", 3),)
        assert answered.retrieved_pages == (("fin_10k", 3),)
        assert answered.cited_pages == (("fin_10k", 3),)
        assert answered.reference_answer == "Cloud operating margin was 31.4%."
        assert answered.candidate_answer == "Cloud segment operating margin was 31.4%."
        assert answered.answer_correct is True
        assert answered.judge_rationale == "matched figure"

        assert refused.outcome_kind == "refused"
        assert refused.answer_type == "abstractive"
        assert refused.question_type == "text"
        assert refused.retrieved_pages == ()
        assert refused.cited_pages == ()
        assert refused.reference_answer == "Not applicable to Q4 margin."
        assert refused.candidate_answer != ""
        assert refused.answer_correct is False
        assert refused.judge_rationale == "outcome_refused"

        out_jsonl = tmp_path / "diag" / "cases.jsonl"
        write_case_diagnostics_jsonl(comparison, out_jsonl)
        lines = out_jsonl.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2

        expected_keys = {
            "profile",
            "case_id",
            "domain",
            "is_out_of_domain",
            "answer_type",
            "question_type",
            "outcome_kind",
            "page_recalled",
            "full_page_recalled",
            "citation_grounded",
            "refused_correctly",
            "answer_correct",
            "judge_rationale",
            "audit_verdict",
            "excluded_from_verified",
            "attempts_used",
            "latency_ms",
            "expected_pages",
            "retrieved_pages",
            "cited_pages",
            "query",
            "reference_answer",
            "candidate_answer",
        }
        rows = [json.loads(line) for line in lines]
        assert set(rows[0].keys()) == expected_keys
        assert set(rows[1].keys()) == expected_keys
        assert rows[0]["profile"] == "v3_hardened"
        assert rows[0]["case_id"] == "fin_answered"
        assert rows[0]["domain"] == "finance"
        assert rows[0]["expected_pages"] == [["fin_10k", 3]]
        assert rows[0]["retrieved_pages"] == [["fin_10k", 3]]
        assert rows[0]["cited_pages"] == [["fin_10k", 3]]
        assert rows[0]["judge_rationale"] == "matched figure"
        assert rows[1]["case_id"] == "fin_refused"
        assert rows[1]["answer_correct"] is False
        assert rows[1]["judge_rationale"] == "outcome_refused"
        assert rows[1]["cited_pages"] == []
        assert rows[0]["audit_verdict"] == ""
        assert rows[0]["excluded_from_verified"] is False

    def test_judge_settings_fallback_and_override(self) -> None:
        fallback = AppSettings(
            openai_api_key="sk-gen",
            openai_base_url="https://gen.example/v1",
            llm_model="gen/model-a",
        )
        assert fallback.resolved_judge_api_key == "sk-gen"
        assert fallback.resolved_judge_base_url == "https://gen.example/v1"
        assert fallback.resolved_judge_model == "gen/model-a"
        fallback_provider = make_judge_provider(fallback)
        assert fallback_provider.llm_model == "gen/model-a"

        override = AppSettings(
            openai_api_key="sk-gen",
            openai_base_url="https://gen.example/v1",
            llm_model="gen/model-a",
            judge_api_key="sk-judge",
            judge_base_url="https://judge.example/v1",
            judge_model="judge/model-b",
        )
        assert override.resolved_judge_api_key == "sk-judge"
        assert override.resolved_judge_base_url == "https://judge.example/v1"
        assert override.resolved_judge_model == "judge/model-b"
        judge_provider = make_judge_provider(override)
        assert judge_provider.llm_model == "judge/model-b"
        assert judge_provider.dimensions == override.embedding_dimensions

    def test_load_audit_manifest_real_file_and_errors(self, tmp_path: pathlib.Path) -> None:
        manifest_path = (
            pathlib.Path(__file__).resolve().parents[1] / "data" / "unidoc_finance_audit.jsonl"
        )
        entries = load_audit_manifest(manifest_path)
        assert len(entries) == 13
        excluded = [e for e in entries.values() if e.exclude_from_verified]
        retained = [e for e in entries.values() if not e.exclude_from_verified]
        assert len(excluded) == 12
        assert len(retained) == 1
        assert retained[0].case_id == "unidoc_fin_17"
        assert retained[0].verdict == "system_error"

        with pytest.raises(FileNotFoundError):
            load_audit_manifest(tmp_path / "missing_audit.jsonl")

        dup_path = tmp_path / "dup_audit.jsonl"
        row = json.dumps(
            {
                "case_id": "dup_1",
                "verdict": "ref_wrong",
                "exclude_from_verified": True,
            }
        )
        dup_path.write_text(f"{row}\n{row}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate case_id 'dup_1'"):
            load_audit_manifest(dup_path)

    async def test_audit_manifest_computes_verified_correctness_while_preserving_raw(
        self, tmp_path: pathlib.Path
    ) -> None:
        class _CaseAwareJudge:
            async def grade(
                self,
                *,
                query: str,
                reference_answer: str,
                candidate_answer: str,
            ) -> JudgeVerdict:
                _ = (query, candidate_answer)
                is_ok = "GOOD" in reference_answer
                return JudgeVerdict(correct=is_ok, rationale="ok" if is_ok else "mismatch")

        cases = [
            EvalCase(
                case_id="case_good",
                query="What was Cloud operating margin?",
                doc_id=DocId("fin_10k"),
                expected_pages=(("fin_10k", 3),),
                reference_answer="GOOD 31.4%",
            ),
            EvalCase(
                case_id="case_ref_wrong",
                query="What was Cloud operating margin in 2024?",
                doc_id=DocId("fin_10k"),
                expected_pages=(("fin_10k", 3),),
                reference_answer="BAD reference",
            ),
            EvalCase(
                case_id="case_sys_err",
                query="What was Enterprise operating margin?",
                doc_id=DocId("fin_10k"),
                expected_pages=(("fin_10k", 3),),
                reference_answer="BAD system miss",
            ),
            EvalCase(
                case_id="ood_1",
                query="How do I bake sourdough bread?",
                is_out_of_domain=True,
            ),
        ]
        audit_entries = {
            "case_ref_wrong": CaseAuditEntry(
                case_id="case_ref_wrong",
                verdict="ref_wrong",
                exclude_from_verified=True,
                evidence_pages=(("fin_10k", 3),),
            ),
            "case_sys_err": CaseAuditEntry(
                case_id="case_sys_err",
                verdict="system_error",
                exclude_from_verified=False,
                evidence_pages=(("fin_10k", 3),),
            ),
        }
        engine = QueryEngine(
            cast(Corpus, _ProfileFakeCorpus(ProfileName.V3_HARDENED, refuse_ood=True)),
            _EvalProvider(),
        )

        # Without audit manifest: verified fields are None/0 and Markdown omits Verified column
        raw_only = await run_ab_benchmark(
            cases,
            {ProfileName.V3_HARDENED: engine},
            dataset_name="finance-raw",
            top_k=5,
            judge=_CaseAwareJudge(),
        )
        raw_m = raw_only.profiles[0]
        assert raw_m.answer_correctness_rate == pytest.approx(1 / 3)
        assert raw_m.verified_in_domain_count is None
        assert raw_m.verified_answer_correctness_rate is None
        assert raw_m.excluded_audit_case_count == 0
        raw_md = render_comparison_markdown(raw_only)
        assert "Verified Correctness" not in raw_md
        assert "Judge Model:" not in raw_md
        assert "Audit Manifest:" not in raw_md

        # With audit manifest: Raw score stays 1/3, Verified excludes only case_ref_wrong -> 1/2
        audited = await run_ab_benchmark(
            cases,
            {ProfileName.V3_HARDENED: engine},
            dataset_name="finance-audited",
            top_k=5,
            judge=_CaseAwareJudge(),
            audit_entries=audit_entries,
            judge_model="judge/model-x",
            audit_manifest_name="unidoc_finance_audit.jsonl",
        )
        m = audited.profiles[0]
        assert m.answer_correctness_rate == pytest.approx(1 / 3)
        assert m.excluded_audit_case_count == 1
        assert m.verified_in_domain_count == 2
        assert m.verified_answer_correctness_rate == pytest.approx(0.5)

        by_id = {r.case_id: r for r in m.results}
        assert by_id["case_good"].audit_verdict == ""
        assert by_id["case_good"].excluded_from_verified is False
        assert by_id["case_ref_wrong"].audit_verdict == "ref_wrong"
        assert by_id["case_ref_wrong"].excluded_from_verified is True
        assert by_id["case_sys_err"].audit_verdict == "system_error"
        assert by_id["case_sys_err"].excluded_from_verified is False

        md = render_comparison_markdown(audited)
        assert "- **Judge Model:** `judge/model-x`" in md
        assert "- **Audit Manifest:** `unidoc_finance_audit.jsonl`" in md
        assert "| Answer Correctness | Verified Correctness |" in md
        assert "| 33.3% | 50.0% (2/3) |" in md

        out_jsonl = tmp_path / "audited_cases.jsonl"
        write_case_diagnostics_jsonl(audited, out_jsonl)
        rows = {
            row["case_id"]: row
            for row in (json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines())
        }
        assert rows["case_ref_wrong"]["audit_verdict"] == "ref_wrong"
        assert rows["case_ref_wrong"]["excluded_from_verified"] is True
        assert rows["case_sys_err"]["audit_verdict"] == "system_error"
        assert rows["case_sys_err"]["excluded_from_verified"] is False

    def test_stratify_cases_by_answer_type_balances_buckets_and_remainders(self) -> None:
        buckets = ("abstractive", "boolean", "extractive", "numerical")
        cases = [
            EvalCase(case_id=f"{b}_{i}", query=f"Q {b} {i}", answer_type=b)
            for b in buckets
            for i in range(6)
        ]
        selected = stratify_cases_by_answer_type(cases, 20)
        assert len(selected) == 20
        counts = {b: sum(1 for c in selected if c.answer_type == b) for b in buckets}
        assert counts == {b: 5 for b in buckets}
        assert stratify_cases_by_answer_type(cases, 20) == selected

        uneven = [
            *[EvalCase(case_id=f"a_{i}", query="qa", answer_type="a") for i in range(2)],
            *[EvalCase(case_id=f"b_{i}", query="qb", answer_type="b") for i in range(10)],
            *[EvalCase(case_id=f"c_{i}", query="qc", answer_type="c") for i in range(10)],
        ]
        uneven_sel = stratify_cases_by_answer_type(uneven, 10)
        assert len(uneven_sel) == 10
        assert sum(1 for c in uneven_sel if c.answer_type == "a") == 2
        assert sum(1 for c in uneven_sel if c.answer_type == "b") == 4
        assert sum(1 for c in uneven_sel if c.answer_type == "c") == 4

        assert stratify_cases_by_answer_type(cases, 0) == []
        assert stratify_cases_by_answer_type([], 5) == []

    def test_build_cross_domain_ood_cases_round_robin_and_single_domain_noop(self) -> None:
        single = [
            EvalCase(case_id="fin_1", query="Q fin 1", domain=DomainId("finance")),
            EvalCase(case_id="fin_2", query="Q fin 2", domain=DomainId("finance")),
        ]
        assert build_cross_domain_ood_cases(single, per_domain=2) == []

        multi = [
            EvalCase(case_id="en_1", query="Energy Q1", domain=DomainId("energy")),
            EvalCase(case_id="en_2", query="Energy Q2", domain=DomainId("energy")),
            EvalCase(case_id="fin_1", query="Finance Q1", domain=DomainId("finance")),
            EvalCase(case_id="fin_2", query="Finance Q2", domain=DomainId("finance")),
            EvalCase(case_id="leg_1", query="Legal Q1", domain=DomainId("legal")),
            EvalCase(case_id="leg_2", query="Legal Q2", domain=DomainId("legal")),
        ]
        assert build_cross_domain_ood_cases(multi, per_domain=0) == []

        ood = build_cross_domain_ood_cases(multi, per_domain=2)
        assert len(ood) == 6
        assert all(c.is_out_of_domain for c in ood)
        by_target = {d: [c for c in ood if str(c.domain) == d] for d in ("energy", "finance", "legal")}
        assert [c.case_id for c in by_target["energy"]] == [
            "hard_ood_energy_from_fin_1",
            "hard_ood_energy_from_leg_1",
        ]
        assert [c.case_id for c in by_target["finance"]] == [
            "hard_ood_finance_from_en_1",
            "hard_ood_finance_from_leg_1",
        ]
        assert [c.case_id for c in by_target["legal"]] == [
            "hard_ood_legal_from_en_1",
            "hard_ood_legal_from_fin_1",
        ]

    def test_discover_domain_doc_ids_nested_and_flat(self, tmp_path: pathlib.Path) -> None:
        nested_root = tmp_path / "nested"
        (nested_root / "finance").mkdir(parents=True)
        (nested_root / "legal").mkdir(parents=True)
        (nested_root / "finance" / "1001.pdf").write_bytes(b"%PDF")
        (nested_root / "finance" / "._1001.pdf").write_bytes(b"appledouble")
        (nested_root / "legal" / "2002.pdf").write_bytes(b"%PDF")
        (nested_root / "stray.pdf").write_bytes(b"%PDF")

        assert discover_domain_doc_ids(nested_root, ("finance", "legal", "energy")) == {
            "finance": {"1001"},
            "legal": {"2002"},
        }

        flat_root = tmp_path / "flat"
        flat_root.mkdir()
        (flat_root / "3003.pdf").write_bytes(b"%PDF")
        assert discover_domain_doc_ids(flat_root, ("finance",)) == {"finance": {"3003"}}
        assert discover_domain_doc_ids(flat_root, ("finance", "legal")) == {}

    def test_load_unidoc_bench_validates_domains_stratifies_and_wraps_finance(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        with pytest.raises(ValueError, match="At least one"):
            load_unidoc_bench(())
        with pytest.raises(ValueError, match="Unknown UniDoc-Bench domain"):
            load_unidoc_bench(("finance", "invalid_domain"))

        fake_rows: dict[str, list[dict[str, Any]]] = {
            "finance": [
                {
                    "question": "Fin Q1?",
                    "gt_image_paths": ["images/finance/f1/f1_page_0001.png"],
                    "answer": "A1",
                    "answer_type": "extractive",
                },
                {
                    "question": "Fin Q2?",
                    "gt_image_paths": ["images/finance/f1/f1_page_0002.png"],
                    "answer": "A2",
                    "answer_type": "numerical",
                },
                {
                    "question": "Fin Q3?",
                    "gt_image_paths": ["images/finance/f_excluded/f_excluded_page_0001.png"],
                    "answer": "A3",
                    "answer_type": "extractive",
                },
            ],
            "legal": [
                {
                    "question": "Legal Q1?",
                    "gt_image_paths": ["images/legal/l1/l1_page_0001.png"],
                    "answer": "LA1",
                    "answer_type": "boolean",
                },
                {
                    "question": "Legal Q2?",
                    "gt_image_paths": ["images/legal/l1/l1_page_0002.png"],
                    "answer": "LA2",
                    "answer_type": "abstractive",
                },
            ],
        }

        class _FakeDatasets:
            @staticmethod
            def load_dataset(name: str, *, data_files: dict[str, str], split: str) -> list[dict[str, Any]]:
                assert name == "Salesforce/UniDoc-Bench"
                assert data_files == {split: f"data/{split}-00000-of-00001.parquet"}
                return fake_rows[split]

        monkeypatch.setattr("hardened_doc_rag.eval_harness.importlib.import_module", lambda _: _FakeDatasets)

        multi = load_unidoc_bench(
            ("finance", "legal"),
            stratified_per_domain=2,
            cross_domain_ood_per_domain=1,
            include_synthetic_ood=False,
            doc_ids_by_domain={"finance": {"f1"}, "legal": {"l1"}},
        )
        in_domain = [c for c in multi if not c.is_out_of_domain]
        hard_ood = [c for c in multi if c.is_out_of_domain]
        assert [c.case_id for c in in_domain] == [
            "unidoc_fin_0",
            "unidoc_fin_1",
            "unidoc_legal_1",
            "unidoc_legal_0",
        ]
        assert len(hard_ood) == 2
        assert {c.case_id for c in hard_ood} == {
            "hard_ood_finance_from_unidoc_legal_1",
            "hard_ood_legal_from_unidoc_fin_0",
        }

        fin_only = load_unidoc_bench_finance(limit=1, include_synthetic_ood=False, doc_ids={"f1"})
        assert [c.case_id for c in fin_only] == ["unidoc_fin_0"]

    async def test_per_domain_metrics_cross_domain_search_and_markdown_breakdown(self) -> None:
        class _StaticJudge:
            async def grade(
                self,
                *,
                query: str,
                reference_answer: str,
                candidate_answer: str,
            ) -> JudgeVerdict:
                _ = (query, candidate_answer)
                return JudgeVerdict(correct=("MATCH" in reference_answer), rationale="checked")

        cases = [
            EvalCase(
                case_id="fin_1",
                query="What was Cloud operating margin?",
                domain=DomainId("finance"),
                doc_id=DocId("fin_10k"),
                expected_pages=(("fin_10k", 3),),
                reference_answer="MATCH 31.4%",
            ),
            EvalCase(
                case_id="leg_1",
                query="What is the indemnity cap?",
                domain=DomainId("legal"),
                doc_id=DocId("fin_10k"),
                expected_pages=(("fin_10k", 3),),
                reference_answer="MISS",
            ),
            EvalCase(
                case_id="hard_ood_legal_from_fin_1",
                query="How do I bake sourdough bread?",
                domain=DomainId("legal"),
                is_out_of_domain=True,
            ),
        ]
        corpus = _ProfileFakeCorpus(ProfileName.V3_HARDENED, refuse_ood=True)
        engine = QueryEngine(cast(Corpus, corpus), _EvalProvider())

        comparison = await run_ab_benchmark(
            cases,
            {ProfileName.V3_HARDENED: engine},
            dataset_name="multi-domain-smoke",
            top_k=5,
            corpus_wide=True,
            cross_domain_search=True,
            judge=_StaticJudge(),
        )
        assert comparison.cross_domain_search is True
        assert corpus.seen_filters == [
            SearchFilter(domain=None, doc_id=None),
            SearchFilter(domain=None, doc_id=None),
            SearchFilter(domain=DomainId("legal"), doc_id=None),
        ]

        m = comparison.profiles[0]
        assert [d.domain for d in m.by_domain] == ["finance", "legal"]
        fin_m, leg_m = m.by_domain
        assert fin_m.in_domain_count == 1
        assert fin_m.ood_count == 0
        assert fin_m.answer_correctness_rate == 1.0
        assert leg_m.in_domain_count == 1
        assert leg_m.ood_count == 1
        assert leg_m.ood_refusal_rate == 1.0
        assert leg_m.answer_correctness_rate == 0.0

        md = render_comparison_markdown(comparison)
        assert "corpus-wide (cross-domain)" in md
        assert "## Per-Domain Breakdown" in md
        assert "### `v3_hardened`" in md
        assert "| `finance` |" in md
        assert "| `legal` |" in md


class TestEvalCli:
    def test_load_pdf_sources_skips_macos_appledouble_files(self, tmp_path: pathlib.Path) -> None:
        (tmp_path / "._hidden.pdf").write_bytes(b"appledouble")
        (tmp_path / "12345.pdf").write_bytes(b"%PDF-1.4")
        sources = load_pdf_sources(tmp_path, domain="finance")
        assert [str(s.doc_id) for s in sources] == ["12345"]
    def test_parse_profile_list(self) -> None:
        assert parse_profile_list("v1_naive, v3_hardened, v1_naive") == [
            ProfileName.V1_NAIVE,
            ProfileName.V3_HARDENED,
        ]
        with pytest.raises(ValueError, match="At least one"):
            parse_profile_list(" , ")
        with pytest.raises(ValueError):
            parse_profile_list("unknown_profile")

    def test_cli_eval_missing_dataset_exits_nonzero(self, tmp_path: pathlib.Path) -> None:
        runner = CliRunner()
        result = runner.invoke(cli_app, ["eval", "--dataset", str(tmp_path / "missing.jsonl")])
        assert result.exit_code == 1
        assert "Eval dataset file not found" in result.output

    def test_cli_eval_writes_markdown_and_cases_output_files(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ds = tmp_path / "mini.jsonl"
        ds.write_text(json.dumps({"query": "What was Cloud margin?"}) + "\n", encoding="utf-8")
        out_md = tmp_path / "out" / "results.md"
        out_cases = tmp_path / "out" / "cases.jsonl"

        fake_comparison = BenchmarkComparison(
            dataset_name="mini.jsonl",
            top_k=5,
            generated_at_utc="2026-01-01T00:00:00+00:00",
            profiles=(
                ProfileEvalMetrics(
                    profile=ProfileName.V3_HARDENED,
                    in_domain_count=1,
                    ood_count=0,
                    page_recall_at_k=1.0,
                    full_page_recall_at_k=1.0,
                    citation_grounding_rate=1.0,
                    ood_refusal_rate=0.0,
                    failed_validation_count=0,
                    total_healing_retries=0,
                    p50_latency_ms=12.0,
                    p95_latency_ms=12.0,
                    results=(
                        CaseEvalResult(
                            case_id="case_1",
                            is_out_of_domain=False,
                            outcome_kind="answered",
                            page_recalled=True,
                            full_page_recalled=True,
                            citation_grounded=True,
                            refused_correctly=False,
                            attempts_used=1,
                            latency_ms=12.0,
                            answer_correct=True,
                            answer_type="extractive",
                            question_type="table",
                            query="What was Cloud margin?",
                            expected_pages=(("fin_10k", 3),),
                            retrieved_pages=(("fin_10k", 3),),
                            cited_pages=(("fin_10k", 3),),
                            reference_answer="31.4%",
                            candidate_answer="Cloud margin was 31.4%.",
                            judge_rationale="exact match",
                        ),
                    ),
                    answer_correctness_rate=1.0,
                ),
            ),
        )

        async def _fake_run_eval(*args: Any, **kwargs: Any) -> BenchmarkComparison:
            _ = (args, kwargs)
            return fake_comparison

        monkeypatch.setattr("hardened_doc_rag.cli._run_eval", _fake_run_eval)
        runner = CliRunner()
        result = runner.invoke(
            cli_app,
            [
                "eval",
                "--dataset",
                str(ds),
                "--profiles",
                "v3_hardened",
                "--output",
                str(out_md),
                "--cases-output",
                str(out_cases),
            ],
        )
        assert result.exit_code == 0
        assert "| `v3_hardened` |" in out_md.read_text(encoding="utf-8")
        rows = [json.loads(line) for line in out_cases.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1
        assert rows[0]["case_id"] == "case_1"
        assert rows[0]["profile"] == "v3_hardened"
        assert rows[0]["judge_rationale"] == "exact match"
        assert rows[0]["cited_pages"] == [["fin_10k", 3]]

    def test_cli_eval_passes_audit_file_and_prints_verified_correctness(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ds = tmp_path / "mini.jsonl"
        ds.write_text(json.dumps({"case_id": "c1", "query": "What was margin?"}) + "\n", encoding="utf-8")
        audit_path = tmp_path / "audit.jsonl"
        audit_path.write_text(
            json.dumps({"case_id": "c1", "verdict": "ref_wrong", "exclude_from_verified": True})
            + "\n",
            encoding="utf-8",
        )

        captured: dict[str, Any] = {}

        async def _fake_run_eval(*args: Any, **kwargs: Any) -> BenchmarkComparison:
            _ = args
            captured.update(kwargs)
            return BenchmarkComparison(
                dataset_name="mini.jsonl",
                top_k=5,
                generated_at_utc="2026-01-01T00:00:00+00:00",
                judge_model="judge/model-x",
                audit_manifest_name=kwargs["audit_manifest_name"],
                profiles=(
                    ProfileEvalMetrics(
                        profile=ProfileName.V3_HARDENED,
                        in_domain_count=2,
                        ood_count=0,
                        page_recall_at_k=1.0,
                        full_page_recall_at_k=1.0,
                        citation_grounding_rate=1.0,
                        ood_refusal_rate=0.0,
                        failed_validation_count=0,
                        total_healing_retries=0,
                        p50_latency_ms=10.0,
                        p95_latency_ms=10.0,
                        answer_correctness_rate=0.5,
                        verified_in_domain_count=1,
                        verified_answer_correctness_rate=1.0,
                        excluded_audit_case_count=1,
                    ),
                ),
            )

        monkeypatch.setattr("hardened_doc_rag.cli._run_eval", _fake_run_eval)
        runner = CliRunner()
        result = runner.invoke(
            cli_app,
            [
                "eval",
                "--dataset",
                str(ds),
                "--profiles",
                "v3_hardened",
                "--audit-file",
                str(audit_path),
            ],
        )
        assert result.exit_code == 0
        assert "c1" in captured["audit_entries"]
        assert captured["audit_manifest_name"] == "audit.jsonl"
        assert "Verified Correctness" in result.output
        assert "100.0% (1/2)" in result.output
        assert "Judge Model:" in result.output

    def test_parse_unidoc_dataset_spec(self) -> None:
        assert parse_unidoc_dataset_spec("unidoc-finance") == ("finance",)
        assert parse_unidoc_dataset_spec("unidoc-all") == UNIDOC_DOMAINS
        assert parse_unidoc_dataset_spec("unidoc:finance, legal, finance") == ("finance", "legal")
        assert parse_unidoc_dataset_spec("eval/custom.jsonl") is None

        with pytest.raises(ValueError, match="At least one"):
            parse_unidoc_dataset_spec("unidoc: , ")
        with pytest.raises(ValueError, match="Unknown UniDoc-Bench domain"):
            parse_unidoc_dataset_spec("unidoc:finance,bogus")

    def test_cli_eval_unidoc_multi_domain_auto_discovers_pdfs_and_forwards_flags(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pdf_root = tmp_path / "pdfs"
        (pdf_root / "finance").mkdir(parents=True)
        (pdf_root / "legal").mkdir(parents=True)
        (pdf_root / "finance" / "doc_f1.pdf").write_bytes(b"%PDF")
        (pdf_root / "legal" / "doc_l1.pdf").write_bytes(b"%PDF")

        load_calls: list[dict[str, Any]] = []
        eval_calls: list[dict[str, Any]] = []

        def _fake_load_unidoc_bench(domains: Sequence[str], **kwargs: Any) -> list[EvalCase]:
            load_calls.append({"domains": tuple(domains), **kwargs})
            return [EvalCase(case_id="c1", query="Q1?", domain=DomainId(domains[0]))]

        async def _fake_run_eval(*args: Any, **kwargs: Any) -> BenchmarkComparison:
            _ = args
            eval_calls.append(dict(kwargs))
            return BenchmarkComparison(
                dataset_name=kwargs["dataset_name"],
                top_k=kwargs["top_k"],
                generated_at_utc="2026-01-01T00:00:00+00:00",
                profiles=(),
                corpus_wide=kwargs["corpus_wide"],
                cross_domain_search=kwargs["cross_domain_search"],
            )

        monkeypatch.setattr("hardened_doc_rag.cli.load_unidoc_bench", _fake_load_unidoc_bench)
        monkeypatch.setattr("hardened_doc_rag.cli._run_eval", _fake_run_eval)

        runner = CliRunner()
        res_subset = runner.invoke(
            cli_app,
            [
                "eval",
                "--dataset",
                "unidoc:finance,legal",
                "--pdf-dir",
                str(pdf_root),
                "--stratified-per-domain",
                "4",
                "--cross-domain-ood",
                "2",
                "--cross-domain-search",
                "--profiles",
                "v3_hardened",
            ],
        )
        assert res_subset.exit_code == 0
        assert load_calls[0] == {
            "domains": ("finance", "legal"),
            "limit_per_domain": None,
            "stratified_per_domain": 4,
            "cross_domain_ood_per_domain": 2,
            "doc_ids_by_domain": {"finance": {"doc_f1"}, "legal": {"doc_l1"}},
        }
        assert eval_calls[0]["cross_domain_search"] is True
        assert eval_calls[0]["dataset_name"] == "Salesforce/UniDoc-Bench (finance, legal)"

        res_all = runner.invoke(
            cli_app,
            [
                "eval",
                "--dataset",
                "unidoc-all",
                "--profiles",
                "v3_hardened",
            ],
        )
        assert res_all.exit_code == 0
        assert load_calls[1]["domains"] == UNIDOC_DOMAINS
        assert eval_calls[1]["dataset_name"] == "Salesforce/UniDoc-Bench (all 8 domains)"

    def test_synthetic_ood_cases_scoped_to_requested_domains(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _FakeDatasets:
            @staticmethod
            def load_dataset(name: str, *, data_files: dict[str, str], split: str) -> list[dict[str, Any]]:
                _ = (name, data_files)
                return [
                    {
                        "id": f"unidoc_{split}_0",
                        "question": f"What is covered in {split}?",
                        "gt_image_paths": [f"{split}_doc_page_1.png"],
                        "answer": "Example.",
                        "answer_type": "text_only",
                        "question_type": "factual_retrieval",
                    }
                ]

        monkeypatch.setattr("hardened_doc_rag.eval_harness.importlib.import_module", lambda _: _FakeDatasets)

        single_legal = load_unidoc_bench(("legal",), include_synthetic_ood=True)
        legal_ood = [c for c in single_legal if c.is_out_of_domain]
        assert len(legal_ood) == len(SYNTHETIC_OOD_CASES)
        assert {str(c.domain) for c in legal_ood} == {"legal"}

        two_dom = load_unidoc_bench(("legal", "healthcare"), include_synthetic_ood=True)
        two_ood = [c for c in two_dom if c.is_out_of_domain]
        assert [str(c.domain) for c in two_ood] == ["legal", "healthcare", "legal", "healthcare"]
