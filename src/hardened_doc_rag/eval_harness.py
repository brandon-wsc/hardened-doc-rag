"""Reproducible A/B evaluation harness comparing V1 (Naive), V2 (Hybrid+Table), and V3 (Hardened).

Evaluates against Salesforce/UniDoc-Bench (all 8 domains) or local JSONL suites plus
synthetic and cross-domain out-of-domain refusal queries, measuring Page Recall@K,
Full-Page Recall@K, Citation Grounding, Out-of-Domain Refusal Rate, Latency (p50/p95),
and Self-Healing Retries.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import math
import pathlib
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from hardened_doc_rag.query_engine import QueryEngine
from hardened_doc_rag.types import (
    AnsweredOutcome,
    ChatMessage,
    DocId,
    DomainId,
    FailedOutcome,
    ModelCompletionDone,
    ModelProvider,
    ProfileName,
    QueryOutcome,
    QueryRequest,
    RefusedOutcome,
    SearchFilter,
)

__all__ = [
    "SYNTHETIC_OOD_CASES",
    "UNIDOC_DOMAINS",
    "AnswerJudge",
    "BenchmarkComparison",
    "CaseAuditEntry",
    "CaseEvalResult",
    "DomainEvalMetrics",
    "EvalCase",
    "JudgeVerdict",
    "ModelProviderAnswerJudge",
    "ProfileEvalMetrics",
    "build_cross_domain_ood_cases",
    "discover_domain_doc_ids",
    "evaluate_profile",
    "load_audit_manifest",
    "load_eval_cases_from_jsonl",
    "load_unidoc_bench",
    "load_unidoc_bench_finance",
    "percentile",
    "render_comparison_markdown",
    "run_ab_benchmark",
    "stratify_cases_by_answer_type",
    "write_case_diagnostics_jsonl",
]

UNIDOC_DOMAINS: tuple[str, ...] = (
    "commerce_manufacturing",
    "construction",
    "crm",
    "education",
    "energy",
    "finance",
    "healthcare",
    "legal",
)
_UNIDOC_DOMAIN_SET: frozenset[str] = frozenset(UNIDOC_DOMAINS)


class CaseAuditEntry(BaseModel):
    """Pixel-verified audit classification for a benchmark reference case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    verdict: Literal[
        "ref_wrong",
        "ref_wrong_gt_page",
        "ref_overscoped",
        "ref_question_mismatch",
        "system_error",
    ]
    exclude_from_verified: bool
    evidence_pages: tuple[tuple[str, int], ...] = ()
    summary: str = ""
    observed_ground_truth: str = ""


class JudgeVerdict(BaseModel):
    """Structured LLM-as-a-Judge verdict for answer correctness against reference_answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    correct: bool
    rationale: str


class AnswerJudge(Protocol):
    async def grade(
        self,
        *,
        query: str,
        reference_answer: str,
        candidate_answer: str,
    ) -> JudgeVerdict: ...


_JUDGE_SYSTEM_PROMPT = (
    "You are a strict financial QA evaluator. Compare the candidate answer against the "
    "reference answer for the given question. Mark `correct: true` ONLY if the candidate "
    "answer conveys the same core factual and numerical conclusion as the reference answer "
    "(minor rounding or equivalent wording is acceptable). Mark `correct: false` if key "
    "numbers, directions, entities, or claims disagree or are missing. Keep `rationale` "
    "concise (one sentence)."
)


class ModelProviderAnswerJudge:
    """Native ModelProvider-backed LLM judge using strict JSON Schema output."""

    def __init__(self, provider: ModelProvider) -> None:
        self._provider = provider
        self._schema = JudgeVerdict.model_json_schema()

    async def grade(
        self,
        *,
        query: str,
        reference_answer: str,
        candidate_answer: str,
    ) -> JudgeVerdict:
        messages = [
            ChatMessage(role="system", content=_JUDGE_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=(
                    f"Question:\n{query}\n\n"
                    f"Reference Answer:\n{reference_answer}\n\n"
                    f"Candidate Answer:\n{candidate_answer}"
                ),
            ),
        ]
        raw_json = ""
        try:
            async for event in self._provider.stream_structured(messages, json_schema=self._schema):
                if isinstance(event, ModelCompletionDone):
                    raw_json = event.raw_json
            return JudgeVerdict.model_validate_json(raw_json)
        except Exception as exc:
            return JudgeVerdict(correct=False, rationale=f"judge_error: {type(exc).__name__}")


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
    full_page_recalled: bool
    citation_grounded: bool
    refused_correctly: bool
    attempts_used: int
    latency_ms: float
    answer_correct: bool | None = None
    answer_type: str = ""
    question_type: str = ""
    query: str = ""
    expected_pages: tuple[tuple[str, int], ...] = ()
    retrieved_pages: tuple[tuple[str, int], ...] = ()
    cited_pages: tuple[tuple[str, int], ...] = ()
    reference_answer: str = ""
    candidate_answer: str = ""
    judge_rationale: str = ""
    audit_verdict: str = ""
    excluded_from_verified: bool = False
    domain: str = ""


@dataclass(frozen=True, slots=True)
class DomainEvalMetrics:
    """Aggregated benchmark metrics for a single domain within a profile."""

    domain: str
    in_domain_count: int
    ood_count: int
    page_recall_at_k: float
    full_page_recall_at_k: float
    citation_grounding_rate: float
    ood_refusal_rate: float
    failed_validation_count: int
    p50_latency_ms: float
    answer_correctness_rate: float | None = None


@dataclass(frozen=True, slots=True)
class ProfileEvalMetrics:
    """Aggregated benchmark metrics for a single RetrievalProfile."""

    profile: ProfileName
    in_domain_count: int
    ood_count: int
    page_recall_at_k: float
    full_page_recall_at_k: float
    citation_grounding_rate: float
    ood_refusal_rate: float
    failed_validation_count: int
    total_healing_retries: int
    p50_latency_ms: float
    p95_latency_ms: float
    results: tuple[CaseEvalResult, ...] = ()
    answer_correctness_rate: float | None = None
    verified_in_domain_count: int | None = None
    verified_answer_correctness_rate: float | None = None
    excluded_audit_case_count: int = 0
    by_domain: tuple[DomainEvalMetrics, ...] = ()


@dataclass(frozen=True, slots=True)
class BenchmarkComparison:
    """Side-by-side comparison across evaluated profiles."""

    dataset_name: str
    top_k: int
    generated_at_utc: str
    profiles: tuple[ProfileEvalMetrics, ...]
    corpus_wide: bool = False
    cross_domain_search: bool = False
    judge_model: str = ""
    audit_manifest_name: str = ""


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


def load_audit_manifest(path: pathlib.Path) -> dict[str, CaseAuditEntry]:
    """Load and validate a JSONL audit manifest keyed by case_id."""
    if not path.exists():
        raise FileNotFoundError(f"Audit manifest file not found: {path}")

    entries: dict[str, CaseAuditEntry] = {}
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        entry = CaseAuditEntry.model_validate_json(stripped)
        if entry.case_id in entries:
            raise ValueError(
                f"Duplicate case_id '{entry.case_id}' in audit manifest {path} (line {idx})"
            )
        entries[entry.case_id] = entry
    return entries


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
                answer_type=str(row.get("answer_type", "")),
                question_type=str(row.get("question_type", "")),
                is_out_of_domain=bool(row.get("is_out_of_domain", False)),
            )
        )

    if include_synthetic_ood and not any(c.is_out_of_domain for c in cases):
        cases.extend(SYNTHETIC_OOD_CASES)
    return cases


def stratify_cases_by_answer_type(
    cases: Sequence[EvalCase],
    target_count: int,
) -> list[EvalCase]:
    """Deterministically select up to `target_count` cases balanced across `answer_type` buckets."""
    if target_count <= 0 or not cases:
        return []

    buckets: dict[str, list[EvalCase]] = {}
    for case in cases:
        buckets.setdefault(case.answer_type, []).append(case)

    bucket_keys = sorted(buckets.keys())
    offsets = {key: 0 for key in bucket_keys}
    selected: list[EvalCase] = []
    while len(selected) < target_count:
        progressed = False
        for key in bucket_keys:
            if len(selected) >= target_count:
                break
            idx = offsets[key]
            bucket = buckets[key]
            if idx < len(bucket):
                selected.append(bucket[idx])
                offsets[key] = idx + 1
                progressed = True
        if not progressed:
            break
    return selected


def build_cross_domain_ood_cases(
    in_domain_cases: Sequence[EvalCase],
    *,
    per_domain: int,
) -> list[EvalCase]:
    """Build Hard-OOD cases by pairing each domain with queries sampled from other domains."""
    if per_domain <= 0:
        return []

    by_domain: dict[str, list[EvalCase]] = {}
    for case in in_domain_cases:
        if case.is_out_of_domain:
            continue
        by_domain.setdefault(str(case.domain), []).append(case)

    domain_names = sorted(by_domain.keys())
    if len(domain_names) < 2:
        return []

    ood_cases: list[EvalCase] = []
    for target_domain in domain_names:
        other_domains = [other for other in domain_names if other != target_domain]
        offsets = {other: 0 for other in other_domains}
        picked = 0
        while picked < per_domain:
            progressed = False
            for other in other_domains:
                if picked >= per_domain:
                    break
                idx = offsets[other]
                pool = by_domain[other]
                if idx < len(pool):
                    src = pool[idx]
                    offsets[other] = idx + 1
                    ood_cases.append(
                        EvalCase(
                            case_id=f"hard_ood_{target_domain}_from_{src.case_id}",
                            query=src.query,
                            domain=DomainId(target_domain),
                            is_out_of_domain=True,
                        )
                    )
                    picked += 1
                    progressed = True
            if not progressed:
                break
    return ood_cases


def discover_domain_doc_ids(
    pdf_dir: pathlib.Path,
    domains: Sequence[str],
) -> dict[str, set[str]]:
    """Discover available PDF doc_ids per domain from `<pdf_dir>/<domain>` or flat `<pdf_dir>`."""
    discovered: dict[str, set[str]] = {}
    for domain in domains:
        subdir = pdf_dir / domain
        if subdir.is_dir():
            ids = {p.stem for p in subdir.glob("*.pdf") if not p.name.startswith(".")}
            if ids:
                discovered[domain] = ids
        elif len(domains) == 1 and pdf_dir.is_dir():
            ids = {p.stem for p in pdf_dir.glob("*.pdf") if not p.name.startswith(".")}
            if ids:
                discovered[domain] = ids
    return discovered


def _load_unidoc_domain_cases(
    datasets_mod: Any,
    domain: str,
    *,
    limit: int | None,
    stratified_count: int | None,
    allowed_docs: set[str] | None,
) -> list[EvalCase]:
    ds = datasets_mod.load_dataset(
        "Salesforce/UniDoc-Bench",
        data_files={domain: f"data/{domain}-00000-of-00001.parquet"},
        split=domain,
    )
    cases: list[EvalCase] = []
    # Preserve historical `unidoc_fin_<idx>` IDs so finance audit manifests stay aligned.
    id_prefix = "unidoc_fin" if domain == "finance" else f"unidoc_{domain}"
    for idx, row in enumerate(ds):
        if stratified_count is None and limit is not None and len(cases) >= limit:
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
                case_id=str(row.get("id", f"{id_prefix}_{idx}")),
                query=raw_query.strip(),
                domain=DomainId(str(row.get("domain") or domain)),
                doc_id=DocId(doc_str) if doc_str else None,
                expected_pages=expected_pages,
                reference_answer=str(row.get("answer") or ""),
                answer_type=str(row.get("answer_type") or ""),
                question_type=str(row.get("question_type") or ""),
                is_out_of_domain=False,
            )
        )

    if stratified_count is not None:
        cases = stratify_cases_by_answer_type(cases, stratified_count)
    if limit is not None:
        cases = cases[:limit]
    return cases


def load_unidoc_bench(
    domains: Sequence[str],
    *,
    limit_per_domain: int | None = None,
    stratified_per_domain: int | None = None,
    include_synthetic_ood: bool = True,
    cross_domain_ood_per_domain: int = 0,
    doc_ids_by_domain: Mapping[str, Collection[str]] | None = None,
) -> list[EvalCase]:
    """Load one or more domains from HuggingFace `Salesforce/UniDoc-Bench`."""
    if not domains:
        raise ValueError("At least one UniDoc-Bench domain must be specified")
    ordered_domains = tuple(dict.fromkeys(domains))
    unknown = [d for d in ordered_domains if d not in _UNIDOC_DOMAIN_SET]
    if unknown:
        valid = ", ".join(UNIDOC_DOMAINS)
        raise ValueError(
            f"Unknown UniDoc-Bench domain(s): {', '.join(unknown)}. Valid domains: {valid}"
        )

    try:
        datasets_mod: Any = importlib.import_module("datasets")
    except ImportError as exc:
        raise RuntimeError(
            "`datasets` is required to load Salesforce/UniDoc-Bench. "
            "Install optional extra via `uv sync --extra eval`."
        ) from exc

    in_domain_cases: list[EvalCase] = []
    for domain in ordered_domains:
        raw_allowed = doc_ids_by_domain.get(domain) if doc_ids_by_domain is not None else None
        allowed_docs = set(raw_allowed) if raw_allowed is not None else None
        in_domain_cases.extend(
            _load_unidoc_domain_cases(
                datasets_mod,
                domain,
                limit=limit_per_domain,
                stratified_count=stratified_per_domain,
                allowed_docs=allowed_docs,
            )
        )

    cases: list[EvalCase] = list(in_domain_cases)
    if cross_domain_ood_per_domain > 0:
        cases.extend(
            build_cross_domain_ood_cases(
                in_domain_cases,
                per_domain=cross_domain_ood_per_domain,
            )
        )
    if include_synthetic_ood:
        for idx, ood_case in enumerate(SYNTHETIC_OOD_CASES):
            target_domain = DomainId(ordered_domains[idx % len(ordered_domains)])
            cases.append(
                EvalCase(
                    case_id=ood_case.case_id,
                    query=ood_case.query,
                    domain=target_domain,
                    doc_id=ood_case.doc_id,
                    expected_pages=ood_case.expected_pages,
                    reference_answer=ood_case.reference_answer,
                    answer_type=ood_case.answer_type,
                    question_type=ood_case.question_type,
                    is_out_of_domain=True,
                )
            )
    return cases


def load_unidoc_bench_finance(
    *,
    limit: int = 25,
    include_synthetic_ood: bool = True,
    doc_ids: Collection[str] | None = None,
) -> list[EvalCase]:
    """Load the finance subset from HuggingFace `Salesforce/UniDoc-Bench`."""
    return load_unidoc_bench(
        ("finance",),
        limit_per_domain=limit,
        include_synthetic_ood=include_synthetic_ood,
        doc_ids_by_domain={"finance": doc_ids} if doc_ids is not None else None,
    )


def _score_case(
    case: EvalCase,
    outcome: QueryOutcome,
    elapsed_ms: float,
    *,
    verdict: JudgeVerdict | None = None,
    audit_entry: CaseAuditEntry | None = None,
) -> CaseEvalResult:
    retrieved_page_set = {(str(c.doc_id), c.page_number) for c in outcome.trace.chunks}
    retrieved_pages = tuple(sorted(retrieved_page_set))
    expected = set(case.expected_pages)

    outcome_kind: Literal["answered", "refused", "failed"]
    cited_pages: tuple[tuple[str, int], ...] = ()
    if isinstance(outcome, AnsweredOutcome):
        cited_page_set = {(c.doc_id, c.page_number) for c in outcome.answer.citations}
        cited_pages = tuple(sorted(cited_page_set))
        outcome_kind = "answered"
        page_recalled = bool(expected & retrieved_page_set) if expected else bool(retrieved_page_set)
        full_page_recalled = (
            expected.issubset(retrieved_page_set) if expected else bool(retrieved_page_set)
        )
        citation_grounded = bool(expected & cited_page_set) if expected else bool(cited_page_set)
        refused_correctly = False
        attempts_used = outcome.attempts_used
        candidate_answer = outcome.answer.answer
    elif isinstance(outcome, RefusedOutcome):
        outcome_kind = "refused"
        page_recalled = bool(expected & retrieved_page_set) if expected else False
        full_page_recalled = expected.issubset(retrieved_page_set) if expected else False
        citation_grounded = False
        refused_correctly = case.is_out_of_domain
        attempts_used = 0
        candidate_answer = outcome.refusal_message
    elif isinstance(outcome, FailedOutcome):
        outcome_kind = "failed"
        page_recalled = bool(expected & retrieved_page_set) if expected else False
        full_page_recalled = expected.issubset(retrieved_page_set) if expected else False
        citation_grounded = False
        refused_correctly = False
        attempts_used = outcome.attempts_used
        candidate_answer = outcome.error_message
    else:
        raise TypeError(f"Unsupported QueryOutcome type: {type(outcome).__name__}")

    return CaseEvalResult(
        case_id=case.case_id,
        is_out_of_domain=case.is_out_of_domain,
        outcome_kind=outcome_kind,
        page_recalled=page_recalled,
        full_page_recalled=full_page_recalled,
        citation_grounded=citation_grounded,
        refused_correctly=refused_correctly,
        attempts_used=attempts_used,
        latency_ms=elapsed_ms,
        answer_correct=verdict.correct if verdict is not None else None,
        answer_type=case.answer_type,
        question_type=case.question_type,
        query=case.query,
        expected_pages=case.expected_pages,
        retrieved_pages=retrieved_pages,
        cited_pages=cited_pages,
        reference_answer=case.reference_answer,
        candidate_answer=candidate_answer,
        judge_rationale=verdict.rationale if verdict is not None else "",
        audit_verdict=audit_entry.verdict if audit_entry is not None else "",
        excluded_from_verified=audit_entry.exclude_from_verified if audit_entry is not None else False,
        domain=str(case.domain),
    )


async def _grade_outcome(
    case: EvalCase,
    outcome: QueryOutcome,
    judge: AnswerJudge | None,
) -> JudgeVerdict | None:
    if judge is None or case.is_out_of_domain or not case.reference_answer.strip():
        return None
    if isinstance(outcome, AnsweredOutcome):
        return await judge.grade(
            query=case.query,
            reference_answer=case.reference_answer,
            candidate_answer=outcome.answer.answer,
        )
    if isinstance(outcome, RefusedOutcome):
        return JudgeVerdict(correct=False, rationale="outcome_refused")
    if isinstance(outcome, FailedOutcome):
        return JudgeVerdict(correct=False, rationale="outcome_failed")
    raise TypeError(f"Unsupported QueryOutcome type: {type(outcome).__name__}")


def _aggregate_domain_metrics(results: Sequence[CaseEvalResult]) -> tuple[DomainEvalMetrics, ...]:
    grouped: dict[str, list[CaseEvalResult]] = {}
    for r in results:
        if not r.domain:
            continue
        grouped.setdefault(r.domain, []).append(r)

    domain_metrics: list[DomainEvalMetrics] = []
    for domain_name in sorted(grouped.keys()):
        dom_results = grouped[domain_name]
        dom_in = [r for r in dom_results if not r.is_out_of_domain]
        dom_ood = [r for r in dom_results if r.is_out_of_domain]
        dom_judged = [r for r in dom_in if r.answer_correct is not None]
        dom_latencies = [r.latency_ms for r in dom_results]

        domain_metrics.append(
            DomainEvalMetrics(
                domain=domain_name,
                in_domain_count=len(dom_in),
                ood_count=len(dom_ood),
                page_recall_at_k=(
                    sum(1 for r in dom_in if r.page_recalled) / len(dom_in) if dom_in else 0.0
                ),
                full_page_recall_at_k=(
                    sum(1 for r in dom_in if r.full_page_recalled) / len(dom_in) if dom_in else 0.0
                ),
                citation_grounding_rate=(
                    sum(1 for r in dom_in if r.citation_grounded) / len(dom_in) if dom_in else 0.0
                ),
                ood_refusal_rate=(
                    sum(1 for r in dom_ood if r.refused_correctly) / len(dom_ood)
                    if dom_ood
                    else 0.0
                ),
                failed_validation_count=sum(1 for r in dom_results if r.outcome_kind == "failed"),
                p50_latency_ms=percentile(dom_latencies, 50.0),
                answer_correctness_rate=(
                    sum(1 for r in dom_judged if r.answer_correct) / len(dom_judged)
                    if dom_judged
                    else None
                ),
            )
        )
    return tuple(domain_metrics)


async def evaluate_profile(
    profile: ProfileName,
    engine: QueryEngine,
    cases: Sequence[EvalCase],
    *,
    top_k: int = 5,
    corpus_wide: bool = False,
    cross_domain_search: bool = False,
    concurrency: int = 5,
    judge: AnswerJudge | None = None,
    audit_entries: Mapping[str, CaseAuditEntry] | None = None,
) -> ProfileEvalMetrics:
    """Run all evaluation cases against one QueryEngine profile and aggregate metrics.

    When `corpus_wide=True`, retrieval searches across all indexed documents in the
    case's domain (`doc_id=None`) rather than scoping to `case.doc_id`.
    When `cross_domain_search=True`, in-domain cases also omit the domain filter
    (`domain=None`) while OOD cases keep `case.domain`.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")

    sem = asyncio.Semaphore(concurrency)

    async def _run_case(case: EvalCase) -> CaseEvalResult:
        filter_domain = None if (cross_domain_search and not case.is_out_of_domain) else case.domain
        filter_doc_id = None if corpus_wide else case.doc_id
        req = QueryRequest(
            query=case.query,
            filters=SearchFilter(domain=filter_domain, doc_id=filter_doc_id),
            top_k=top_k,
        )
        async with sem:
            started = perf_counter()
            outcome = await engine.ask(req).collect()
            elapsed_ms = (perf_counter() - started) * 1000.0
            verdict = await _grade_outcome(case, outcome, judge)
        audit_entry = audit_entries.get(case.case_id) if audit_entries is not None else None
        return _score_case(case, outcome, elapsed_ms, verdict=verdict, audit_entry=audit_entry)

    results = list(await asyncio.gather(*(_run_case(case) for case in cases)))

    in_domain = [r for r in results if not r.is_out_of_domain]
    ood = [r for r in results if r.is_out_of_domain]
    latencies = [r.latency_ms for r in results]
    judged = [r for r in in_domain if r.answer_correct is not None]

    page_recall = (
        sum(1 for r in in_domain if r.page_recalled) / len(in_domain) if in_domain else 0.0
    )
    full_page_recall = (
        sum(1 for r in in_domain if r.full_page_recalled) / len(in_domain) if in_domain else 0.0
    )
    citation_grounding = (
        sum(1 for r in in_domain if r.citation_grounded) / len(in_domain) if in_domain else 0.0
    )
    answer_correctness = (
        sum(1 for r in judged if r.answer_correct) / len(judged) if judged else None
    )
    verified_in_domain_count: int | None = None
    verified_answer_correctness: float | None = None
    excluded_audit_case_count = 0
    if audit_entries is not None:
        excluded_audit_case_count = sum(1 for r in in_domain if r.excluded_from_verified)
        verified_in_domain = [r for r in in_domain if not r.excluded_from_verified]
        verified_in_domain_count = len(verified_in_domain)
        verified_judged = [r for r in verified_in_domain if r.answer_correct is not None]
        verified_answer_correctness = (
            sum(1 for r in verified_judged if r.answer_correct) / len(verified_judged)
            if verified_judged
            else None
        )
    ood_refusal = sum(1 for r in ood if r.refused_correctly) / len(ood) if ood else 0.0
    failed_count = sum(1 for r in results if r.outcome_kind == "failed")
    healing_retries = sum(r.attempts_used - 1 for r in results if r.attempts_used > 1)

    return ProfileEvalMetrics(
        profile=profile,
        in_domain_count=len(in_domain),
        ood_count=len(ood),
        page_recall_at_k=page_recall,
        full_page_recall_at_k=full_page_recall,
        citation_grounding_rate=citation_grounding,
        ood_refusal_rate=ood_refusal,
        failed_validation_count=failed_count,
        total_healing_retries=healing_retries,
        p50_latency_ms=percentile(latencies, 50.0),
        p95_latency_ms=percentile(latencies, 95.0),
        results=tuple(results),
        answer_correctness_rate=answer_correctness,
        verified_in_domain_count=verified_in_domain_count,
        verified_answer_correctness_rate=verified_answer_correctness,
        excluded_audit_case_count=excluded_audit_case_count,
        by_domain=_aggregate_domain_metrics(results),
    )


async def run_ab_benchmark(
    cases: Sequence[EvalCase],
    engines_by_profile: Mapping[ProfileName, QueryEngine],
    *,
    dataset_name: str = "unidoc-bench-finance",
    top_k: int = 5,
    corpus_wide: bool = False,
    cross_domain_search: bool = False,
    concurrency: int = 5,
    judge: AnswerJudge | None = None,
    audit_entries: Mapping[str, CaseAuditEntry] | None = None,
    judge_model: str = "",
    audit_manifest_name: str = "",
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
                cross_domain_search=cross_domain_search,
                concurrency=concurrency,
                judge=judge,
                audit_entries=audit_entries,
            )
        )
    return BenchmarkComparison(
        dataset_name=dataset_name,
        top_k=top_k,
        generated_at_utc=datetime.now(UTC).isoformat(),
        profiles=tuple(metrics),
        corpus_wide=corpus_wide,
        cross_domain_search=cross_domain_search,
        judge_model=judge_model,
        audit_manifest_name=audit_manifest_name,
    )


def _render_per_domain_markdown(profiles: Sequence[ProfileEvalMetrics]) -> list[str]:
    if not any(len(m.by_domain) > 1 for m in profiles):
        return []

    lines: list[str] = ["", "## Per-Domain Breakdown"]
    for m in profiles:
        if not m.by_domain:
            continue
        dom_has_correctness = any(d.answer_correctness_rate is not None for d in m.by_domain)
        dom_headers = [
            "Domain",
            "In-Domain",
            "OOD",
            "Page Recall@K",
            "Full-Page Recall@K",
            "Citation Grounding",
        ]
        if dom_has_correctness:
            dom_headers.append("Answer Correctness")
        dom_headers.extend(["OOD Refusal", "Failed Validations", "p50 (ms)"])

        lines.extend(
            [
                "",
                f"### `{m.profile.value}`",
                "",
                "| " + " | ".join(dom_headers) + " |",
                "| --- |" + " ---: |" * (len(dom_headers) - 1),
            ]
        )
        for d in m.by_domain:
            dom_cells = [
                f"`{d.domain}`",
                str(d.in_domain_count),
                str(d.ood_count),
                f"{d.page_recall_at_k * 100:.1f}%",
                f"{d.full_page_recall_at_k * 100:.1f}%",
                f"{d.citation_grounding_rate * 100:.1f}%",
            ]
            if dom_has_correctness:
                dom_cells.append(
                    f"{d.answer_correctness_rate * 100:.1f}%"
                    if d.answer_correctness_rate is not None
                    else "N/A"
                )
            dom_cells.extend(
                [
                    f"{d.ood_refusal_rate * 100:.1f}%",
                    str(d.failed_validation_count),
                    f"{d.p50_latency_ms:.1f}",
                ]
            )
            lines.append("| " + " | ".join(dom_cells) + " |")
    return lines


def _format_scope_label(comparison: BenchmarkComparison) -> str:
    if comparison.corpus_wide and comparison.cross_domain_search:
        return "corpus-wide (cross-domain)"
    if comparison.corpus_wide:
        return "corpus-wide (all docs in domain)"
    if comparison.cross_domain_search:
        return "single-doc (cross-domain)"
    return "single-doc (filtered by doc_id)"


def render_comparison_markdown(comparison: BenchmarkComparison) -> str:
    """Render a clean Markdown A/B benchmark table suitable for `eval/results_comparison.md`."""
    scope_label = _format_scope_label(comparison)
    has_correctness = any(m.answer_correctness_rate is not None for m in comparison.profiles)
    has_verified = any(m.verified_answer_correctness_rate is not None for m in comparison.profiles)

    headers = [
        "Profile",
        "In-Domain",
        "OOD",
        "Page Recall@K",
        "Full-Page Recall@K",
        "Citation Grounding",
    ]
    if has_correctness:
        headers.append("Answer Correctness")
    if has_verified:
        headers.append("Verified Correctness")
    headers.extend(
        [
            "OOD Refusal Rate",
            "Failed Validations",
            "Healing Retries",
            "p50 (ms)",
            "p95 (ms)",
        ]
    )

    header = "| " + " | ".join(headers) + " |"
    divider = "| --- |" + " ---: |" * (len(headers) - 1)

    lines = [
        "# Evaluation Comparison — `hardened-doc-rag`",
        "",
        f"- **Dataset:** `{comparison.dataset_name}`",
        f"- **Retrieval Scope:** `{scope_label}`",
        f"- **Top-K:** `{comparison.top_k}`",
    ]
    if comparison.judge_model:
        lines.append(f"- **Judge Model:** `{comparison.judge_model}`")
    if comparison.audit_manifest_name:
        lines.append(f"- **Audit Manifest:** `{comparison.audit_manifest_name}`")
    lines.extend(
        [
            f"- **Generated (UTC):** `{comparison.generated_at_utc}`",
            "",
            header,
            divider,
        ]
    )
    for m in comparison.profiles:
        cells = [
            f"`{m.profile.value}`",
            str(m.in_domain_count),
            str(m.ood_count),
            f"{m.page_recall_at_k * 100:.1f}%",
            f"{m.full_page_recall_at_k * 100:.1f}%",
            f"{m.citation_grounding_rate * 100:.1f}%",
        ]
        if has_correctness:
            cells.append(
                f"{m.answer_correctness_rate * 100:.1f}%"
                if m.answer_correctness_rate is not None
                else "N/A"
            )
        if has_verified:
            if m.verified_answer_correctness_rate is not None:
                if m.verified_in_domain_count is not None:
                    cells.append(
                        f"{m.verified_answer_correctness_rate * 100:.1f}% "
                        f"({m.verified_in_domain_count}/{m.in_domain_count})"
                    )
                else:
                    cells.append(f"{m.verified_answer_correctness_rate * 100:.1f}%")
            else:
                cells.append("N/A")
        cells.extend(
            [
                f"{m.ood_refusal_rate * 100:.1f}%",
                str(m.failed_validation_count),
                str(m.total_healing_retries),
                f"{m.p50_latency_ms:.1f}",
                f"{m.p95_latency_ms:.1f}",
            ]
        )
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(_render_per_domain_markdown(comparison.profiles))
    lines.append("")
    return "\n".join(lines)


def write_case_diagnostics_jsonl(comparison: BenchmarkComparison, path: pathlib.Path) -> None:
    """Write per-case diagnostic traces as JSONL (one row per profile and case)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    for profile_metrics in comparison.profiles:
        profile_name = profile_metrics.profile.value
        for case_result in profile_metrics.results:
            record = {
                "profile": profile_name,
                "case_id": case_result.case_id,
                "domain": case_result.domain,
                "is_out_of_domain": case_result.is_out_of_domain,
                "answer_type": case_result.answer_type,
                "question_type": case_result.question_type,
                "outcome_kind": case_result.outcome_kind,
                "page_recalled": case_result.page_recalled,
                "full_page_recalled": case_result.full_page_recalled,
                "citation_grounded": case_result.citation_grounded,
                "refused_correctly": case_result.refused_correctly,
                "answer_correct": case_result.answer_correct,
                "judge_rationale": case_result.judge_rationale,
                "audit_verdict": case_result.audit_verdict,
                "excluded_from_verified": case_result.excluded_from_verified,
                "attempts_used": case_result.attempts_used,
                "latency_ms": case_result.latency_ms,
                "expected_pages": [[doc, page] for doc, page in case_result.expected_pages],
                "retrieved_pages": [[doc, page] for doc, page in case_result.retrieved_pages],
                "cited_pages": [[doc, page] for doc, page in case_result.cited_pages],
                "query": case_result.query,
                "reference_answer": case_result.reference_answer,
                "candidate_answer": case_result.candidate_answer,
            }
            rows.append(json.dumps(record, ensure_ascii=False))
    path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
