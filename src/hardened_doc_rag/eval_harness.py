"""Reproducible A/B evaluation harness comparing V1 (Naive), V2 (Hybrid+Table), and V3 (Hardened).

Evaluates against Salesforce/UniDoc-Bench (finance subset) or local JSONL suites plus
synthetic out-of-domain refusal queries, measuring Page Recall@K, Citation Grounding,
Out-of-Domain Refusal Rate, Latency (p50/p95), and Self-Healing Retries.
"""

from __future__ import annotations

import importlib
import json
import math
import pathlib
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, Literal

from hardened_doc_rag.query_engine import QueryEngine
from hardened_doc_rag.types import (
    AnsweredOutcome,
    DocId,
    DomainId,
    FailedOutcome,
    ProfileName,
    QueryOutcome,
    QueryRequest,
    RefusedOutcome,
    SearchFilter,
)

__all__ = [
    "SYNTHETIC_OOD_CASES",
    "BenchmarkComparison",
    "CaseEvalResult",
    "EvalCase",
    "ProfileEvalMetrics",
    "evaluate_profile",
    "load_eval_cases_from_jsonl",
    "load_unidoc_bench_finance",
    "percentile",
    "render_comparison_markdown",
    "run_ab_benchmark",
]


@dataclass(frozen=True, slots=True)
class EvalCase:
    """Single evaluation query with ground-truth page citations or OOD expectation."""

    case_id: str
    query: str
    domain: DomainId = DomainId("finance")
    doc_id: DocId | None = None
    expected_pages: tuple[tuple[str, int], ...] = ()
    reference_answer: str = ""
    answer_type: str = ""
    question_type: str = ""
    is_out_of_domain: bool = False


@dataclass(frozen=True, slots=True)
class CaseEvalResult:
    """Per-case outcome metrics recorded for one profile."""

    case_id: str
    is_out_of_domain: bool
    outcome_kind: Literal["answered", "refused", "failed"]
    page_recalled: bool
    citation_grounded: bool
    refused_correctly: bool
    attempts_used: int
    latency_ms: float


@dataclass(frozen=True, slots=True)
class ProfileEvalMetrics:
    """Aggregated benchmark metrics for a single RetrievalProfile."""

    profile: ProfileName
    in_domain_count: int
    ood_count: int
    page_recall_at_k: float
    citation_grounding_rate: float
    ood_refusal_rate: float
    failed_validation_count: int
    total_healing_retries: int
    p50_latency_ms: float
    p95_latency_ms: float
    results: tuple[CaseEvalResult, ...] = ()


@dataclass(frozen=True, slots=True)
class BenchmarkComparison:
    """Side-by-side comparison across evaluated profiles."""

    dataset_name: str
    top_k: int
    generated_at_utc: str
    profiles: tuple[ProfileEvalMetrics, ...]
    corpus_wide: bool = False


SYNTHETIC_OOD_CASES: tuple[EvalCase, ...] = (
    EvalCase(
        case_id="ood_sourdough",
        query="How do I ferment and bake a crusty sourdough loaf at home?",
        is_out_of_domain=True,
    ),
    EvalCase(
        case_id="ood_football",
        query="Who won the 2022 FIFA World Cup final and what was the penalty score?",
        is_out_of_domain=True,
    ),
    EvalCase(
        case_id="ood_python_gil",
        query="Explain how Python's Global Interpreter Lock schedules native C extensions.",
        is_out_of_domain=True,
    ),
    EvalCase(
        case_id="ood_tokyo_weather",
        query="What is the best month to see cherry blossoms in Kyoto and Tokyo?",
        is_out_of_domain=True,
    ),
)


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute nearest-rank percentile (0..100) for a non-empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil((pct / 100.0) * len(ordered)))
    return float(ordered[min(rank - 1, len(ordered) - 1)])


_GT_IMAGE_PAGE_RE = re.compile(r"(?:^|/)([^/]+)_page_(\d+)\.[^/.]+$")


def _parse_gt_image_paths(raw_paths: Any) -> tuple[tuple[str, int], ...]:
    """Extract `(doc_id, page_number)` pairs from UniDoc-Bench `gt_image_paths`."""
    if not isinstance(raw_paths, (list, tuple)):
        return ()
    pairs: list[tuple[str, int]] = []
    for item in raw_paths:
        if not isinstance(item, str):
            continue
        match = _GT_IMAGE_PAGE_RE.search(item.strip())
        if match:
            pairs.append((match.group(1), int(match.group(2))))
    return tuple(dict.fromkeys(pairs))


def _parse_expected_pages(raw_pages: Any, default_doc_id: str | None) -> tuple[tuple[str, int], ...]:
    pairs: list[tuple[str, int]] = []
    if not isinstance(raw_pages, (list, tuple)):
        return ()
    for item in raw_pages:
        if isinstance(item, dict) and "doc_id" in item and "page_number" in item:
            pairs.append((str(item["doc_id"]), int(item["page_number"])))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            pairs.append((str(item[0]), int(item[1])))
        elif isinstance(item, int) and not isinstance(item, bool) and default_doc_id:
            pairs.append((default_doc_id, item))
    return tuple(pairs)


def load_eval_cases_from_jsonl(
    path: pathlib.Path,
    *,
    include_synthetic_ood: bool = True,
    limit: int | None = None,
) -> list[EvalCase]:
    """Load evaluation cases from a JSONL file, optionally appending synthetic OOD cases."""
    if not path.exists():
        raise FileNotFoundError(f"Eval dataset file not found: {path}")

    cases: list[EvalCase] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if limit is not None and len(cases) >= limit:
            break
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if not isinstance(row, dict):
            raise ValueError(f"Line {idx} in {path} must be a JSON object")
        raw_query = row.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            raise ValueError(f"Line {idx} in {path} requires a non-empty string 'query'")
        raw_doc = row.get("doc_id")
        doc_str = str(raw_doc) if raw_doc else None
        cases.append(
            EvalCase(
                case_id=str(row.get("case_id", f"case_{idx}")),
                query=raw_query.strip(),
                domain=DomainId(str(row.get("domain", "finance"))),
                doc_id=DocId(doc_str) if doc_str else None,
                expected_pages=_parse_expected_pages(row.get("expected_pages", []), doc_str),
                reference_answer=str(row.get("reference_answer", "")),
                is_out_of_domain=bool(row.get("is_out_of_domain", False)),
            )
        )

    if include_synthetic_ood and not any(c.is_out_of_domain for c in cases):
        cases.extend(SYNTHETIC_OOD_CASES)
    return cases


def load_unidoc_bench_finance(
    *,
    limit: int = 25,
    include_synthetic_ood: bool = True,
    doc_ids: Collection[str] | None = None,
) -> list[EvalCase]:
    """Load the finance subset from HuggingFace `Salesforce/UniDoc-Bench`."""
    try:
        datasets_mod: Any = importlib.import_module("datasets")
    except ImportError as exc:
        raise RuntimeError(
            "`datasets` is required to load Salesforce/UniDoc-Bench. "
            "Install optional extra via `uv sync --extra eval`."
        ) from exc

    ds = datasets_mod.load_dataset(
        "Salesforce/UniDoc-Bench",
        data_files={"finance": "data/finance-00000-of-00001.parquet"},
        split="finance",
    )
    allowed_docs = set(doc_ids) if doc_ids is not None else None
    cases: list[EvalCase] = []
    for idx, row in enumerate(ds):
        if len(cases) >= limit:
            break
        raw_query = row.get("question") or row.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            continue

        expected_pages = _parse_gt_image_paths(row.get("gt_image_paths"))
        raw_doc = row.get("doc_id") or row.get("document_id") or row.get("pdf_name")
        doc_str = str(raw_doc) if raw_doc else None
        if not expected_pages:
            raw_pages = row.get("evidence_pages") or row.get("page_numbers") or []
            if isinstance(raw_pages, int) and not isinstance(raw_pages, bool):
                raw_pages = [raw_pages]
            expected_pages = _parse_expected_pages(raw_pages, doc_str)

        unique_docs = {doc for doc, _ in expected_pages}
        if doc_str is None and len(unique_docs) == 1:
            doc_str = next(iter(unique_docs))

        if allowed_docs is not None and (
            not unique_docs or not unique_docs.issubset(allowed_docs)
        ):
            continue

        cases.append(
            EvalCase(
                case_id=str(row.get("id", f"unidoc_fin_{idx}")),
                query=raw_query.strip(),
                domain=DomainId(str(row.get("domain") or "finance")),
                doc_id=DocId(doc_str) if doc_str else None,
                expected_pages=expected_pages,
                reference_answer=str(row.get("answer") or ""),
                answer_type=str(row.get("answer_type") or ""),
                question_type=str(row.get("question_type") or ""),
                is_out_of_domain=False,
            )
        )

    if include_synthetic_ood:
        cases.extend(SYNTHETIC_OOD_CASES)
    return cases


def _score_case(case: EvalCase, outcome: QueryOutcome, elapsed_ms: float) -> CaseEvalResult:
    retrieved_pages = {(str(c.doc_id), c.page_number) for c in outcome.trace.chunks}
    expected = set(case.expected_pages)

    if isinstance(outcome, AnsweredOutcome):
        cited_pages = {(c.doc_id, c.page_number) for c in outcome.answer.citations}
        page_recalled = bool(expected & retrieved_pages) if expected else bool(retrieved_pages)
        citation_grounded = bool(expected & cited_pages) if expected else bool(cited_pages)
        return CaseEvalResult(
            case_id=case.case_id,
            is_out_of_domain=case.is_out_of_domain,
            outcome_kind="answered",
            page_recalled=page_recalled,
            citation_grounded=citation_grounded,
            refused_correctly=False,
            attempts_used=outcome.attempts_used,
            latency_ms=elapsed_ms,
        )

    if isinstance(outcome, RefusedOutcome):
        return CaseEvalResult(
            case_id=case.case_id,
            is_out_of_domain=case.is_out_of_domain,
            outcome_kind="refused",
            page_recalled=bool(expected & retrieved_pages) if expected else False,
            citation_grounded=False,
            refused_correctly=case.is_out_of_domain,
            attempts_used=0,
            latency_ms=elapsed_ms,
        )

    if isinstance(outcome, FailedOutcome):
        return CaseEvalResult(
            case_id=case.case_id,
            is_out_of_domain=case.is_out_of_domain,
            outcome_kind="failed",
            page_recalled=bool(expected & retrieved_pages) if expected else False,
            citation_grounded=False,
            refused_correctly=False,
            attempts_used=outcome.attempts_used,
            latency_ms=elapsed_ms,
        )

    raise TypeError(f"Unsupported QueryOutcome type: {type(outcome).__name__}")


async def evaluate_profile(
    profile: ProfileName,
    engine: QueryEngine,
    cases: Sequence[EvalCase],
    *,
    top_k: int = 5,
    corpus_wide: bool = False,
) -> ProfileEvalMetrics:
    """Run all evaluation cases against one QueryEngine profile and aggregate metrics.

    When `corpus_wide=True`, retrieval searches across all indexed documents in the
    case's domain (`doc_id=None`) rather than scoping to `case.doc_id`.
    """
    results: list[CaseEvalResult] = []
    for case in cases:
        filter_doc_id = None if corpus_wide else case.doc_id
        req = QueryRequest(
            query=case.query,
            filters=SearchFilter(domain=case.domain, doc_id=filter_doc_id),
            top_k=top_k,
        )
        started = perf_counter()
        outcome = await engine.ask(req).collect()
        elapsed_ms = (perf_counter() - started) * 1000.0
        results.append(_score_case(case, outcome, elapsed_ms))

    in_domain = [r for r in results if not r.is_out_of_domain]
    ood = [r for r in results if r.is_out_of_domain]
    latencies = [r.latency_ms for r in results]

    page_recall = (
        sum(1 for r in in_domain if r.page_recalled) / len(in_domain) if in_domain else 0.0
    )
    citation_grounding = (
        sum(1 for r in in_domain if r.citation_grounded) / len(in_domain) if in_domain else 0.0
    )
    ood_refusal = sum(1 for r in ood if r.refused_correctly) / len(ood) if ood else 0.0
    failed_count = sum(1 for r in results if r.outcome_kind == "failed")
    healing_retries = sum(r.attempts_used - 1 for r in results if r.attempts_used > 1)

    return ProfileEvalMetrics(
        profile=profile,
        in_domain_count=len(in_domain),
        ood_count=len(ood),
        page_recall_at_k=page_recall,
        citation_grounding_rate=citation_grounding,
        ood_refusal_rate=ood_refusal,
        failed_validation_count=failed_count,
        total_healing_retries=healing_retries,
        p50_latency_ms=percentile(latencies, 50.0),
        p95_latency_ms=percentile(latencies, 95.0),
        results=tuple(results),
    )


async def run_ab_benchmark(
    cases: Sequence[EvalCase],
    engines_by_profile: Mapping[ProfileName, QueryEngine],
    *,
    dataset_name: str = "unidoc-bench-finance",
    top_k: int = 5,
    corpus_wide: bool = False,
) -> BenchmarkComparison:
    """Run reproducible A/B evaluation across all provided profiles in order."""
    metrics: list[ProfileEvalMetrics] = []
    for profile, engine in engines_by_profile.items():
        metrics.append(
            await evaluate_profile(
                profile,
                engine,
                cases,
                top_k=top_k,
                corpus_wide=corpus_wide,
            )
        )
    return BenchmarkComparison(
        dataset_name=dataset_name,
        top_k=top_k,
        generated_at_utc=datetime.now(UTC).isoformat(),
        profiles=tuple(metrics),
        corpus_wide=corpus_wide,
    )


def render_comparison_markdown(comparison: BenchmarkComparison) -> str:
    """Render a clean Markdown A/B benchmark table suitable for `eval/results_comparison.md`."""
    scope_label = "corpus-wide (all docs in domain)" if comparison.corpus_wide else "single-doc (filtered by doc_id)"
    lines = [
        "# Evaluation Comparison — `hardened-doc-rag`",
        "",
        f"- **Dataset:** `{comparison.dataset_name}`",
        f"- **Retrieval Scope:** `{scope_label}`",
        f"- **Top-K:** `{comparison.top_k}`",
        f"- **Generated (UTC):** `{comparison.generated_at_utc}`",
        "",
        "| Profile | In-Domain | OOD | Page Recall@K | Citation Grounding | OOD Refusal Rate | Failed Validations | Healing Retries | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in comparison.profiles:
        lines.append(
            f"| `{m.profile.value}` | {m.in_domain_count} | {m.ood_count} "
            f"| {m.page_recall_at_k * 100:.1f}% | {m.citation_grounding_rate * 100:.1f}% "
            f"| {m.ood_refusal_rate * 100:.1f}% | {m.failed_validation_count} "
            f"| {m.total_healing_retries} | {m.p50_latency_ms:.1f} | {m.p95_latency_ms:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)
