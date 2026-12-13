"""Typer CLI entry point (`hardened-rag ingest | serve`)."""

from __future__ import annotations

import asyncio
import json
import pathlib
from typing import Annotated, Any

import typer
import uvicorn
from psycopg_pool import AsyncConnectionPool

from hardened_doc_rag.config import AppSettings
from hardened_doc_rag.corpus import Corpus
from hardened_doc_rag.providers import make_provider
from hardened_doc_rag.types import PROFILES, DocId, DomainId, PdfSource, ProfileName
from hardened_doc_rag.web import create_app_from_env

__all__ = ["app", "load_pdf_sources", "main"]

app = typer.Typer(
    name="hardened-rag",
    help="Fault-tolerant PDF RAG CLI (ingest PDFs, serve FastAPI + Chainlit).",
    no_args_is_help=True,
)


def load_pdf_sources(path: pathlib.Path, *, domain: str) -> list[PdfSource]:
    """Load one PDF file or all sorted `*.pdf` files in a directory into PdfSource objects."""
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    pdf_files = [path] if path.is_file() else sorted(path.glob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF files found at: {path}")

    domain_id = DomainId(domain)
    sources: list[PdfSource] = []
    for pdf_file in pdf_files:
        sources.append(
            PdfSource(
                doc_id=DocId(pdf_file.stem),
                domain=domain_id,
                raw_bytes=pdf_file.read_bytes(),
                source_name=pdf_file.name,
            )
        )
    return sources


async def _run_ingest(
    sources: list[PdfSource],
    *,
    profile: ProfileName,
    force: bool,
    settings: AppSettings,
) -> dict[str, Any]:
    provider = make_provider(settings)
    async with AsyncConnectionPool(conninfo=settings.database_url, open=False) as pool:
        corpus = Corpus(
            pool,
            provider,
            profile=PROFILES[profile],
            thresholds=settings.relevance_thresholds,
        )
        await corpus.ensure_ready()
        report = await corpus.ingest(sources, force_reingest=force)

    return {
        "profile": report.profile.value,
        "total_documents": len(report.documents),
        "total_indexed_pages": report.total_indexed_pages,
        "total_quarantined_pages": report.total_quarantined_pages,
        "documents": [
            {
                "doc_id": str(doc.doc_id),
                "indexed_pages": doc.indexed_pages,
                "quarantined_pages": doc.quarantined_pages,
                "skipped_idempotent": doc.skipped_idempotent,
                "quarantine_breakdown": {
                    reason.value: count for reason, count in doc.quarantine_breakdown.items()
                },
            }
            for doc in report.documents
        ],
    }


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
) -> None:
    """Parse, quarantine, chunk, dedup, embed, and index PDFs into PostgreSQL."""
    try:
        sources = load_pdf_sources(path, domain=domain)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    summary = asyncio.run(
        _run_ingest(sources, profile=profile, force=force, settings=AppSettings())
    )
    typer.echo(json.dumps(summary, indent=2))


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
