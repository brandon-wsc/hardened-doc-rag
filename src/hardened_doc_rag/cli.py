"""Typer CLI entry point (`hardened-rag preparse | ingest | rebuild-index | eval | serve`)."""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Annotated, Any

import typer
import uvicorn

from hardened_doc_rag.config import AppSettings
from hardened_doc_rag.corpus import (
    DEFAULT_PREPARSE_BATCH_SIZE,
    HNSW_VECTOR_INDEX_NAME,
    Corpus,
    DoclingOcrMode,
    HnswIndexMode,
    ParserUnavailableError,
    PdfReadFailure,
    preparse_pdfs,
    rebuild_vector_index,
    validate_maintenance_work_mem,
)
from hardened_doc_rag.eval_harness import (
    UNIDOC_DOMAINS,
    BenchmarkComparison,
    CaseAuditEntry,
    EvalCase,
    ModelProviderAnswerJudge,
    discover_domain_doc_ids,
    load_audit_manifest,
    load_eval_cases_from_jsonl,
    load_unidoc_bench,
    render_comparison_markdown,
    run_ab_benchmark,
    write_case_diagnostics_jsonl,
)
from hardened_doc_rag.providers import (
    make_fallback_providers,
    make_judge_provider,
    make_page_image_store,
    make_provider,
    make_query_visual_reader,
    make_reranker,
    make_visual_describer,
)
from hardened_doc_rag.query_engine import QueryEngine
from hardened_doc_rag.types import (
    PROFILES,
    DocId,
    DomainId,
    PdfSource,
    ProfileName,
    ProviderError,
)
from hardened_doc_rag.web import create_app_from_env, make_db_pool

__all__ = [
    "app",
    "discover_pdf_paths",
    "iter_pdf_sources",
    "load_pdf_sources",
    "main",
    "parse_profile_list",
    "parse_unidoc_dataset_spec",
]

app = typer.Typer(
    name="hardened-rag",
    help="Fault-tolerant PDF RAG CLI (ingest PDFs, run A/B eval, serve FastAPI + Chainlit).",
    no_args_is_help=True,
)


def discover_pdf_paths(path: pathlib.Path, *, recursive: bool = True) -> list[pathlib.Path]:
    """Discover one PDF file or sorted `*.pdf` files in a directory (ignoring dot-prefixed paths)."""
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")
    if path.is_file():
        return [path]

    candidates = path.rglob("*.pdf") if recursive else path.glob("*.pdf")
    pdf_files = sorted(
        p
        for p in candidates
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(path).parts)
    )
    if not pdf_files:
        raise ValueError(f"No PDF files found at: {path}")
    by_stem: dict[str, list[pathlib.Path]] = {}
    for pdf_file in pdf_files:
        by_stem.setdefault(pdf_file.stem, []).append(pdf_file)
    duplicates = {stem: files for stem, files in by_stem.items() if len(files) > 1}
    if duplicates:
        detail = "; ".join(
            f"{stem}: {', '.join(str(f) for f in files)}"
            for stem, files in sorted(duplicates.items())
        )
        raise ValueError(
            "Duplicate PDF file stems map to the same doc_id "
            f"(rename the files or use --no-recursive): {detail}"
        )
    return pdf_files


def iter_pdf_sources(
    pdf_paths: Sequence[pathlib.Path], *, domain: str
) -> Iterator[PdfSource | PdfReadFailure]:
    """Lazily read one PDF file at a time into PdfSource objects."""
    domain_id = DomainId(domain)
    for pdf_file in pdf_paths:
        doc_id = DocId(pdf_file.stem)
        try:
            raw_bytes = pdf_file.read_bytes()
            source = PdfSource(
                doc_id=doc_id,
                domain=domain_id,
                raw_bytes=raw_bytes,
                source_name=pdf_file.name,
            )
        except (OSError, ValueError) as exc:
            yield PdfReadFailure(doc_id=doc_id, cause=exc)
            continue
        yield source


def load_pdf_sources(
    path: pathlib.Path, *, domain: str, recursive: bool = True
) -> list[PdfSource]:
    """Load one PDF file or all sorted `*.pdf` files in a directory into PdfSource objects."""
    sources: list[PdfSource] = []
    for source in iter_pdf_sources(
        discover_pdf_paths(path, recursive=recursive), domain=domain
    ):
        if isinstance(source, PdfReadFailure):
            raise source.cause
        sources.append(source)
    return sources


async def _run_ingest(
    sources: Iterable[PdfSource | PdfReadFailure],
    *,
    profile: ProfileName,
    force: bool,
    parse_cache_dir: pathlib.Path | None,
    enable_vlm: bool,
    allow_fallback_parser: bool = False,
    total_documents: int | None = None,
    continue_on_error: bool = True,
    on_progress: Callable[[str], None] | None = None,
    hnsw_index: HnswIndexMode = HnswIndexMode.KEEP,
    maintenance_work_mem: str | None = None,
    settings: AppSettings,
) -> dict[str, Any]:
    validated_mem = (
        validate_maintenance_work_mem(maintenance_work_mem)
        if maintenance_work_mem is not None
        else None
    )
    provider = make_provider(settings)
    visual_describer = make_visual_describer(settings) if enable_vlm else None
    resolved_cache_dir = parse_cache_dir or (
        pathlib.Path(settings.parse_cache_dir) if settings.parse_cache_dir else None
    )
    hnsw_summary: dict[str, Any] | None = None
    async with make_db_pool(settings.database_url, max_size=8, server=False) as pool:
        corpus = Corpus(
            pool,
            provider,
            profile=PROFILES[profile],
            thresholds=settings.relevance_thresholds,
            parse_cache_dir=resolved_cache_dir,
            allow_fallback_parser=allow_fallback_parser,
            visual_describer=visual_describer,
            persist_batch_pages=settings.ingest_persist_batch_pages,
        )
        create_vector_index = hnsw_index == HnswIndexMode.KEEP
        await corpus.ensure_ready(create_vector_index=create_vector_index)
        if hnsw_index in (HnswIndexMode.DEFER, HnswIndexMode.SKIP):
            dropped = await corpus.drop_vector_index()
            if on_progress is not None:
                state = "dropped" if dropped else "not present"
                on_progress(
                    f"HNSW index ({HNSW_VECTOR_INDEX_NAME}) {state} for --hnsw-index {hnsw_index.value}."
                )
        try:
            report = await corpus.ingest(
                sources,
                force_reingest=force,
                continue_on_error=continue_on_error,
                on_progress=on_progress,
                total_documents=total_documents,
            )
        except Exception:
            if hnsw_index != HnswIndexMode.KEEP and on_progress is not None:
                on_progress(
                    "Note: HNSW vector index is dropped; run `hardened-rag rebuild-index` to restore it."
                )
            raise

        if hnsw_index == HnswIndexMode.DEFER:
            if on_progress is not None:
                on_progress(f"Rebuilding HNSW index ({HNSW_VECTOR_INDEX_NAME})...")
            rebuild_res = await corpus.rebuild_vector_index(maintenance_work_mem=validated_mem)
            hnsw_summary = {
                "mode": HnswIndexMode.DEFER.value,
                "index_name": rebuild_res.index_name,
                "status": rebuild_res.status,
                "maintenance_work_mem": rebuild_res.maintenance_work_mem,
                "elapsed_seconds": rebuild_res.elapsed_seconds,
            }
        elif hnsw_index == HnswIndexMode.SKIP:
            hnsw_summary = {
                "mode": HnswIndexMode.SKIP.value,
                "status": "dropped",
            }

    documents_payload: list[dict[str, Any]] = []
    for doc in report.documents:
        entry: dict[str, Any] = {
            "doc_id": str(doc.doc_id),
            "indexed_pages": doc.indexed_pages,
            "quarantined_pages": doc.quarantined_pages,
            "skipped_idempotent": doc.skipped_idempotent,
            "quarantine_breakdown": {
                reason.value: count for reason, count in doc.quarantine_breakdown.items()
            },
            "parser_breakdown": doc.parser_breakdown,
        }
        if doc.error is not None:
            entry["error"] = doc.error
        documents_payload.append(entry)

    payload: dict[str, Any] = {
        "profile": report.profile.value,
        "total_documents": len(report.documents),
        "total_indexed_pages": report.total_indexed_pages,
        "total_quarantined_pages": report.total_quarantined_pages,
        "total_failed_documents": report.failed_documents,
        "parser_breakdown": report.parser_breakdown,
        "documents": documents_payload,
    }
    if hnsw_summary is not None:
        payload["hnsw_index"] = hnsw_summary
    return payload


async def _run_rebuild_index(
    *,
    maintenance_work_mem: str | None,
    concurrently: bool,
    force: bool,
    settings: AppSettings,
) -> dict[str, Any]:
    async with make_db_pool(settings.database_url, max_size=2, server=False) as pool:
        result = await rebuild_vector_index(
            pool,
            maintenance_work_mem=maintenance_work_mem,
            concurrently=concurrently,
            force=force,
        )
    return {
        "index_name": result.index_name,
        "status": result.status,
        "concurrently": result.concurrently,
        "maintenance_work_mem": result.maintenance_work_mem,
        "elapsed_seconds": result.elapsed_seconds,
    }


def _clear_existing_output(value: pathlib.Path | None) -> pathlib.Path | None:
    """Unlink a stale output artifact before the command runs so failed runs leave no old results."""
    if value is not None:
        value.unlink(missing_ok=True)
    return value


def _write_failures_manifest(
    failures_output: pathlib.Path,
    *,
    domain: str | None = None,
    documents: Sequence[Mapping[str, Any]],
) -> None:
    failed_docs = [doc for doc in documents if doc.get("error")]
    if not failed_docs:
        failures_output.unlink(missing_ok=True)
        return
    failures_output.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for doc in failed_docs:
        entry: dict[str, Any] = {"doc_id": doc["doc_id"]}
        if domain is not None:
            entry["domain"] = domain
        entry["error"] = doc["error"]
        lines.append(json.dumps(entry))
    failures_output.write_text("\n".join(lines) + "\n", encoding="utf-8")


@app.command()
def preparse(
    path: Annotated[
        pathlib.Path, typer.Argument(help="PDF file or directory of PDFs to pre-parse with Docling.")
    ],
    parse_cache_dir: Annotated[
        pathlib.Path | None,
        typer.Option(
            "--parse-cache-dir",
            help="Directory to cache extracted PDF page Markdown by file SHA-256 (falls back to PARSE_CACHE_DIR).",
        ),
    ] = None,
    workers: Annotated[
        int,
        typer.Option(
            "--workers",
            min=1,
            help="Number of parallel worker processes for Docling parsing.",
        ),
    ] = max(1, min(4, os.cpu_count() or 1)),
    ocr: Annotated[
        DoclingOcrMode,
        typer.Option(
            "--ocr",
            help=(
                "OCR strategy: auto (two-pass: fast digital pass, then OCR only scanned PDFs), "
                "on (OCR every PDF), or off (never run OCR)."
            ),
        ),
    ] = DoclingOcrMode.AUTO,
    batch_size: Annotated[
        int,
        typer.Option(
            "--batch-size",
            min=1,
            max=64,
            help="Docling layout/table/OCR batch size per worker (16 is safe on 15-24GB GPUs).",
        ),
    ] = DEFAULT_PREPARSE_BATCH_SIZE,
    recursive: Annotated[
        bool,
        typer.Option(
            "--recursive/--no-recursive",
            help="Recursively scan subdirectories for PDF files.",
        ),
    ] = True,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-parse PDFs even if already present in the parse cache."),
    ] = False,
    continue_on_error: Annotated[
        bool,
        typer.Option(
            "--continue-on-error/--fail-fast",
            help="Isolate per-document failures instead of aborting the batch.",
        ),
    ] = True,
    failures_output: Annotated[
        pathlib.Path | None,
        typer.Option(
            "--failures-output",
            help="Optional JSONL file path to write failed document entries.",
            callback=_clear_existing_output,
        ),
    ] = None,
) -> None:
    """Pre-parse PDFs in parallel with Docling into the content-addressed parse cache."""
    settings = AppSettings()
    resolved_cache_dir = parse_cache_dir or (
        pathlib.Path(settings.parse_cache_dir) if settings.parse_cache_dir else None
    )
    if resolved_cache_dir is None:
        typer.echo(
            "Error: --parse-cache-dir (or PARSE_CACHE_DIR env var) is required for preparse.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        pdf_paths = discover_pdf_paths(path, recursive=recursive)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        report = preparse_pdfs(
            pdf_paths,
            cache_dir=resolved_cache_dir,
            workers=workers,
            force=force,
            continue_on_error=continue_on_error,
            ocr_mode=ocr,
            batch_size=batch_size,
            on_progress=lambda msg: typer.echo(msg, err=True),
        )
    except (ParserUnavailableError, RuntimeError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    documents_payload: list[dict[str, Any]] = []
    for doc in report.documents:
        entry: dict[str, Any] = {
            "doc_id": str(doc.doc_id),
            "source_path": doc.source_path,
            "status": doc.status,
            "page_count": doc.page_count,
        }
        if doc.file_sha256 is not None:
            entry["file_sha256"] = str(doc.file_sha256)
        if doc.ocr_used:
            entry["ocr_used"] = True
        if doc.error is not None:
            entry["error"] = doc.error
        documents_payload.append(entry)

    if failures_output is not None:
        _write_failures_manifest(failures_output, documents=documents_payload)

    summary: dict[str, Any] = {
        "cache_dir": report.cache_dir,
        "workers": report.workers,
        "ocr_mode": report.ocr_mode.value,
        "batch_size": report.batch_size,
        "total_documents": report.total_documents,
        "parsed_documents": report.parsed_documents,
        "ocr_documents": report.ocr_documents,
        "cached_documents": report.cached_documents,
        "failed_documents": report.failed_documents,
        "total_pages": report.total_pages,
        "documents": documents_payload,
    }
    typer.echo(json.dumps(summary, indent=2))


@app.command()
def ingest(
    path: Annotated[pathlib.Path, typer.Argument(help="PDF file or directory of PDFs to ingest.")],
    domain: Annotated[str, typer.Option("--domain", help="Document domain label.")] = "finance",
    profile: Annotated[
        ProfileName, typer.Option("--profile", help="Retrieval profile to index under.")
    ] = ProfileName.V3_HARDENED,
    force: Annotated[
        bool, typer.Option("--force", help="Force re-ingestion even if content hash matches.")
    ] = False,
    parse_cache_dir: Annotated[
        pathlib.Path | None,
        typer.Option(
            "--parse-cache-dir",
            help="Optional directory to cache extracted PDF page Markdown by file SHA-256.",
        ),
    ] = None,
    vlm: Annotated[
        bool,
        typer.Option(
            "--vlm/--no-vlm",
            help="Use configured VLM_MODEL to describe chart/figure pages (V3_HARDENED only).",
        ),
    ] = True,
    allow_fallback_parser: Annotated[
        bool,
        typer.Option(
            "--allow-fallback-parser",
            help="Allow falling back to PyMuPDF+pdfplumber when Docling is unavailable or fails.",
        ),
    ] = False,
    recursive: Annotated[
        bool,
        typer.Option(
            "--recursive/--no-recursive",
            help="Recursively scan subdirectories for PDF files.",
        ),
    ] = True,
    continue_on_error: Annotated[
        bool,
        typer.Option(
            "--continue-on-error/--fail-fast",
            help="Isolate per-document failures instead of aborting the batch.",
        ),
    ] = True,
    failures_output: Annotated[
        pathlib.Path | None,
        typer.Option(
            "--failures-output",
            help="Optional JSONL file path to write failed document entries.",
            callback=_clear_existing_output,
        ),
    ] = None,
    hnsw_index: Annotated[
        HnswIndexMode,
        typer.Option(
            "--hnsw-index",
            help=(
                "keep: maintain HNSW index during ingest; "
                "defer: drop before ingest and rebuild after; "
                "skip: drop and leave dropped until `hardened-rag rebuild-index`."
            ),
        ),
    ] = HnswIndexMode.KEEP,
    maintenance_work_mem: Annotated[
        str | None,
        typer.Option(
            "--maintenance-work-mem",
            help="Optional PostgreSQL maintenance_work_mem when rebuilding HNSW index in defer mode, e.g. 512MB.",
        ),
    ] = None,
) -> None:
    """Parse, quarantine, chunk, dedup, embed, and index PDFs into PostgreSQL."""
    if maintenance_work_mem is not None:
        try:
            maintenance_work_mem = validate_maintenance_work_mem(maintenance_work_mem)
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    try:
        pdf_paths = discover_pdf_paths(path, recursive=recursive)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    try:
        summary = asyncio.run(
            _run_ingest(
                iter_pdf_sources(pdf_paths, domain=domain),
                profile=profile,
                force=force,
                parse_cache_dir=parse_cache_dir,
                enable_vlm=vlm,
                allow_fallback_parser=allow_fallback_parser,
                total_documents=len(pdf_paths),
                continue_on_error=continue_on_error,
                on_progress=lambda msg: typer.echo(msg, err=True),
                hnsw_index=hnsw_index,
                maintenance_work_mem=maintenance_work_mem,
                settings=AppSettings(),
            )
        )
    except (ParserUnavailableError, ProviderError, ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if failures_output is not None:
        _write_failures_manifest(
            failures_output,
            domain=domain,
            documents=summary.get("documents", []),
        )

    if hnsw_index == HnswIndexMode.SKIP:
        typer.echo(
            "Note: HNSW vector index was left dropped (--hnsw-index skip). "
            "Run `hardened-rag rebuild-index` after bulk ingest completes.",
            err=True,
        )

    parser_breakdown: dict[str, int] = summary.get("parser_breakdown", {})
    fallback_pages = sum(
        count
        for parser, count in parser_breakdown.items()
        if parser.startswith("pymupdf_pdfplumber")
    )
    if fallback_pages > 0:
        typer.echo(
            f"Warning: {fallback_pages} page(s) were parsed with the PyMuPDF+pdfplumber fallback "
            "instead of Docling (not written to parse cache).",
            err=True,
        )
    typer.echo(json.dumps(summary, indent=2))


@app.command(name="rebuild-index")
def rebuild_index(
    maintenance_work_mem: Annotated[
        str | None,
        typer.Option(
            "--maintenance-work-mem",
            help="Optional PostgreSQL maintenance_work_mem for the HNSW index build, e.g. 512MB.",
        ),
    ] = None,
    concurrently: Annotated[
        bool,
        typer.Option(
            "--concurrently/--no-concurrently",
            help="Build the HNSW index with CREATE INDEX CONCURRENTLY.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Drop and rebuild the HNSW index even if it already exists and is valid.",
        ),
    ] = False,
) -> None:
    """Build or rebuild the PostgreSQL halfvec HNSW vector index on document_chunks."""
    if maintenance_work_mem is not None:
        try:
            maintenance_work_mem = validate_maintenance_work_mem(maintenance_work_mem)
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc

    try:
        summary = asyncio.run(
            _run_rebuild_index(
                maintenance_work_mem=maintenance_work_mem,
                concurrently=concurrently,
                force=force,
                settings=AppSettings(),
            )
        )
    except (ValueError, RuntimeError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(json.dumps(summary, indent=2))


def parse_profile_list(raw: str) -> list[ProfileName]:
    """Parse a deduplicated comma-separated list of ProfileName values."""
    profiles = list(
        dict.fromkeys(
            ProfileName(part.strip()) for part in raw.split(",") if part.strip()
        )
    )
    if not profiles:
        raise ValueError("At least one retrieval profile must be specified")
    return profiles


def parse_unidoc_dataset_spec(dataset: str) -> tuple[str, ...] | None:
    """Resolve a UniDoc-Bench dataset specifier to domain names, or None for a local JSONL path."""
    if dataset == "unidoc-finance":
        return ("finance",)
    if dataset == "unidoc-all":
        return UNIDOC_DOMAINS
    if dataset.startswith("unidoc:"):
        raw_domains = dataset[len("unidoc:") :]
        domains = tuple(dict.fromkeys(part.strip() for part in raw_domains.split(",") if part.strip()))
        if not domains:
            raise ValueError("At least one UniDoc-Bench domain must follow 'unidoc:'")
        valid_set = set(UNIDOC_DOMAINS)
        unknown = [d for d in domains if d not in valid_set]
        if unknown:
            valid = ", ".join(UNIDOC_DOMAINS)
            raise ValueError(
                f"Unknown UniDoc-Bench domain(s): {', '.join(unknown)}. Valid domains: {valid}"
            )
        return domains
    return None


async def _run_eval(
    cases: list[EvalCase],
    *,
    profiles: list[ProfileName],
    dataset_name: str,
    top_k: int,
    corpus_wide: bool,
    cross_domain_search: bool = False,
    concurrency: int,
    use_judge: bool,
    enable_rerank: bool = True,
    pdf_dir: pathlib.Path | None = None,
    enable_query_vlm: bool = True,
    audit_entries: Mapping[str, CaseAuditEntry] | None = None,
    audit_manifest_name: str = "",
    settings: AppSettings,
) -> BenchmarkComparison:
    provider = make_provider(settings)
    fallback_providers = make_fallback_providers(settings, share_from=provider)
    reranker = make_reranker(settings) if enable_rerank else None
    visual_reader = make_query_visual_reader(settings) if enable_query_vlm else None
    page_image_store = (
        make_page_image_store(settings, pdf_dir=pdf_dir) if enable_query_vlm else None
    )
    judge_provider = make_judge_provider(settings) if use_judge else None
    judge = ModelProviderAnswerJudge(judge_provider) if judge_provider is not None else None
    async with make_db_pool(
        settings.database_url,
        max_size=max(8, concurrency * 2),
        server=False,
    ) as pool:
        engines: dict[ProfileName, QueryEngine] = {}
        schema_ready = False
        for profile in profiles:
            corpus = Corpus(
                pool,
                provider,
                profile=PROFILES[profile],
                thresholds=settings.relevance_thresholds,
                reranker=reranker,
            )
            if not schema_ready:
                await corpus.ensure_ready()
                schema_ready = True
            engines[profile] = QueryEngine(
                corpus,
                provider,
                fallback_providers=fallback_providers,
                visual_reader=visual_reader,
                page_image_store=page_image_store,
                generation_policy=settings.generation_policy,
            )
        return await run_ab_benchmark(
            cases,
            engines,
            dataset_name=dataset_name,
            top_k=top_k,
            corpus_wide=corpus_wide,
            cross_domain_search=cross_domain_search,
            concurrency=concurrency,
            judge=judge,
            audit_entries=audit_entries,
            judge_model=settings.resolved_judge_model if use_judge else "",
            audit_manifest_name=audit_manifest_name,
        )


@app.command(name="eval")
def eval_cmd(
    dataset: Annotated[
        str,
        typer.Option(
            "--dataset",
            help=(
                "Path to a JSONL eval file, 'unidoc-finance', 'unidoc-all', "
                "or 'unidoc:<dom1>,<dom2>,...' for Salesforce/UniDoc-Bench."
            ),
        ),
    ] = "unidoc-finance",
    profiles: Annotated[
        str,
        typer.Option(
            "--profiles",
            help="Comma-separated profiles to compare (v1_naive,v2_hybrid_table,v3_hardened).",
        ),
    ] = "v1_naive,v2_hybrid_table,v3_hardened",
    top_k: Annotated[
        int, typer.Option("--top-k", min=1, max=30, help="Retrieval top-K per query.")
    ] = 5,
    limit: Annotated[
        int, typer.Option("--limit", min=1, help="Maximum in-domain cases to evaluate (per domain for UniDoc).")
    ] = 25,
    stratified_per_domain: Annotated[
        int | None,
        typer.Option(
            "--stratified-per-domain",
            min=1,
            help="Stratify up to N cases per UniDoc domain balanced across answer_type buckets.",
        ),
    ] = None,
    cross_domain_ood: Annotated[
        int,
        typer.Option(
            "--cross-domain-ood",
            min=0,
            help="Add N cross-domain Hard-OOD refusal queries per domain (requires >= 2 domains).",
        ),
    ] = 0,
    doc_ids: Annotated[
        str | None,
        typer.Option(
            "--doc-ids",
            help="Optional comma-separated doc_ids to filter UniDoc-Bench cases.",
        ),
    ] = None,
    corpus_wide: Annotated[
        bool,
        typer.Option(
            "--corpus-wide/--single-doc",
            help="Search across all indexed documents in domain (default) vs filter by case doc_id.",
        ),
    ] = True,
    cross_domain_search: Annotated[
        bool,
        typer.Option(
            "--cross-domain-search/--domain-filtered",
            help="Search across all domains for in-domain cases vs filter by case domain (default).",
        ),
    ] = False,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", min=1, max=32, help="Max concurrent eval queries per profile."),
    ] = 5,
    judge: Annotated[
        bool,
        typer.Option(
            "--judge/--no-judge",
            help="Grade answer correctness against reference_answer via LLM-as-a-Judge.",
        ),
    ] = True,
    rerank: Annotated[
        bool,
        typer.Option(
            "--rerank/--no-rerank",
            help="Use configured RERANK_MODEL for second-stage reranking (V3_HARDENED only).",
        ),
    ] = True,
    pdf_dir: Annotated[
        pathlib.Path | None,
        typer.Option(
            "--pdf-dir",
            help="Optional directory of source PDFs (<doc_id>.pdf) for query-time visual reading.",
        ),
    ] = None,
    query_vlm: Annotated[
        bool,
        typer.Option(
            "--query-vlm/--no-query-vlm",
            help="Inspect retrieved visual page PNGs at query time via QUERY_VLM_MODEL (V3_HARDENED only).",
        ),
    ] = True,
    output: Annotated[
        pathlib.Path | None,
        typer.Option(
            "--output",
            help="Optional Markdown file path to write results.",
            callback=_clear_existing_output,
        ),
    ] = None,
    cases_output: Annotated[
        pathlib.Path | None,
        typer.Option(
            "--cases-output",
            help="Optional JSONL file path to write per-case diagnostic traces.",
            callback=_clear_existing_output,
        ),
    ] = None,
    audit_file: Annotated[
        pathlib.Path | None,
        typer.Option(
            "--audit-file",
            help="Optional JSONL audit manifest marking defective benchmark reference cases.",
        ),
    ] = None,
) -> None:
    """Run reproducible V1/V2/V3 A/B evaluation and emit a Markdown comparison table."""
    try:
        parsed_profiles = parse_profile_list(profiles)
        audit_entries = load_audit_manifest(audit_file) if audit_file is not None else None
        target_domains = parse_unidoc_dataset_spec(dataset)
        if target_domains is not None:
            doc_ids_by_domain: dict[str, set[str]] | None
            if doc_ids:
                explicit_ids = {part.strip() for part in doc_ids.split(",") if part.strip()}
                doc_ids_by_domain = (
                    {domain_name: explicit_ids for domain_name in target_domains}
                    if explicit_ids
                    else None
                )
            elif pdf_dir is not None:
                discovered = discover_domain_doc_ids(pdf_dir, target_domains)
                doc_ids_by_domain = discovered if discovered else None
            else:
                doc_ids_by_domain = None

            cases = load_unidoc_bench(
                target_domains,
                limit_per_domain=None if stratified_per_domain is not None else limit,
                stratified_per_domain=stratified_per_domain,
                cross_domain_ood_per_domain=cross_domain_ood,
                doc_ids_by_domain=doc_ids_by_domain,
            )
            if dataset == "unidoc-finance":
                dataset_name = "Salesforce/UniDoc-Bench (finance)"
            elif dataset == "unidoc-all":
                dataset_name = "Salesforce/UniDoc-Bench (all 8 domains)"
            else:
                dataset_name = f"Salesforce/UniDoc-Bench ({', '.join(target_domains)})"
        else:
            ds_path = pathlib.Path(dataset)
            cases = load_eval_cases_from_jsonl(ds_path, limit=limit)
            dataset_name = ds_path.name
        comparison = asyncio.run(
            _run_eval(
                cases,
                profiles=parsed_profiles,
                dataset_name=dataset_name,
                top_k=top_k,
                corpus_wide=corpus_wide,
                cross_domain_search=cross_domain_search,
                concurrency=concurrency,
                use_judge=judge,
                enable_rerank=rerank,
                pdf_dir=pdf_dir,
                enable_query_vlm=query_vlm,
                audit_entries=audit_entries,
                audit_manifest_name=audit_file.name if audit_file is not None else "",
                settings=AppSettings(),
            )
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    markdown = render_comparison_markdown(comparison)
    if cases_output is not None:
        write_case_diagnostics_jsonl(comparison, cases_output)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(markdown, encoding="utf-8")
    typer.echo(markdown)


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8000,
    no_ui: Annotated[
        bool, typer.Option("--no-ui", help="Run FastAPI API only without mounting Chainlit UI.")
    ] = False,
    secure_cookies: Annotated[
        bool, typer.Option("--secure-cookies", help="Set Secure flag on session cookies.")
    ] = False,
) -> None:
    """Start the FastAPI + Chainlit server."""
    try:
        fastapi_app = create_app_from_env(mount_ui=not no_ui, secure_cookies=secure_cookies)
    except (RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    uvicorn.run(fastapi_app, host=host, port=port)


def main() -> None:
    app()
