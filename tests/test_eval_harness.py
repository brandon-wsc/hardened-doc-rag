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
from hardened_doc_rag.cli import load_pdf_sources, parse_profile_list
from hardened_doc_rag.corpus import Corpus
from hardened_doc_rag.eval_harness import (
    SYNTHETIC_OOD_CASES,
    EvalCase,
    JudgeVerdict,
    ModelProviderAnswerJudge,
    _parse_gt_image_paths,
    load_eval_cases_from_jsonl,
    percentile,
    render_comparison_markdown,
    run_ab_benchmark,
)
from hardened_doc_rag.query_engine import QueryEngine
from hardened_doc_rag.types import (
    PROFILES,
    VECTOR_DIMENSIONS,
    ChatMessage,
    ChunkId,
    DocId,
    DomainId,
    EmbedPurpose,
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
    ) -> AsyncIterator[ModelStreamChunk]:
        _ = (messages, json_schema)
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
            ) -> AsyncIterator[ModelStreamChunk]:
                _ = (messages, json_schema)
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

    def test_cli_eval_writes_markdown_output_file(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ds = tmp_path / "mini.jsonl"
        ds.write_text(json.dumps({"query": "What was Cloud margin?"}) + "\n", encoding="utf-8")
        out_md = tmp_path / "out" / "results.md"

        async def _fake_run_eval(*args: Any, **kwargs: Any) -> str:
            _ = (args, kwargs)
            return "# Mock Eval Table\n"

        monkeypatch.setattr("hardened_doc_rag.cli._run_eval", _fake_run_eval)
        runner = CliRunner()
        result = runner.invoke(
            cli_app,
            ["eval", "--dataset", str(ds), "--profiles", "v3_hardened", "--output", str(out_md)],
        )
        assert result.exit_code == 0
        assert out_md.read_text(encoding="utf-8") == "# Mock Eval Table\n"
