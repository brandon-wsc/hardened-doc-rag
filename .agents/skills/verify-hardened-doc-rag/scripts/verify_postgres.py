#!/usr/bin/env python3
"""Live-Postgres verification helper for verify-hardened-doc-rag."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import importlib.util
import json
import os
import pathlib
import shutil
import socket
import sys
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import httpx
import psycopg
from psycopg_pool import AsyncConnectionPool

from hardened_doc_rag.access import COOKIE_NAME, AccessGate, AccessPolicy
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
    GenerationOptions,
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
from hardened_doc_rag.web import create_app

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
_VERIFY_MAGIC_TOKEN = "verify-magic-token-12345"
_VERIFY_SESSION_SECRET = "v" * 32
_VERIFY_CHAINLIT_JWT_SECRET = "c" * 32


class _DeterministicProvider:
    """Offline ModelProvider stub isolating only the external OpenAI/OpenRouter boundary."""

    def __init__(self) -> None:
        self.stream_calls = 0

    @property
    def dimensions(self) -> int:
        return VECTOR_DIMENSIONS

    async def embed(self, texts: Sequence[str], *, purpose: EmbedPurpose) -> list[Vector]:
        _ = purpose
        return [tuple(_embed_stub_vector(text)) for text in texts]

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


def _embed_stub_vector(text: str) -> list[float]:
    """Map in-domain finance language near e0 and everything else near e2."""
    lower = text.lower()
    if "cloud" in lower or "operating margin" in lower or "segment" in lower:
        vec = [0.0] * VECTOR_DIMENSIONS
        vec[0] = 0.98
        vec[1] = 0.19
        return vec
    vec = [0.0] * VECTOR_DIMENSIONS
    vec[2] = 1.0
    return vec


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


class _StubOpenAIState:
    """Counter-bearing state for the deterministic OpenAI-compatible HTTP stub."""

    def __init__(self, *, doc_id: str, page_number: int, quote: str, answer: str) -> None:
        self.doc_id = doc_id
        self.page_number = page_number
        self.quote = quote
        self.answer = answer
        self._lock = threading.Lock()
        self.embedding_calls = 0
        self.chat_calls = 0
        self.rerank_calls = 0

    def record(self, field: str) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + 1)

    @property
    def chat_call_count(self) -> int:
        with self._lock:
            return self.chat_calls

    def cited_answer_json(self) -> str:
        return json.dumps(
            {
                "answer": self.answer,
                "citations": [
                    {"doc_id": self.doc_id, "page_number": self.page_number, "quote": self.quote}
                ],
                "confidence_note": None,
            }
        )


def _sse_chunk(delta: dict[str, Any], *, finish_reason: str | None = None) -> str:
    payload = {
        "id": "chatcmpl-verify",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "stub-llm",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload)}\n\n"


def _stream_sse_body(content: str) -> bytes:
    third = max(1, len(content) // 3)
    parts = [content[:third], content[third : 2 * third], content[2 * third :]]
    body = ""
    for idx, part in enumerate(parts):
        if not part:
            continue
        delta: dict[str, Any] = {"content": part}
        if idx == 0:
            delta["role"] = "assistant"
        body += _sse_chunk(delta)
    body += _sse_chunk({}, finish_reason="stop")
    usage = {
        "id": "chatcmpl-verify",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "stub-llm",
        "choices": [],
        "usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
    }
    body += f"data: {json.dumps(usage)}\n\n"
    body += "data: [DONE]\n\n"
    return body.encode("utf-8")


def _make_stub_handler(state: _StubOpenAIState) -> type[BaseHTTPRequestHandler]:
    class _StubHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if urlparse(self.path).path == "/healthz":
                self._send_json(200, {"status": "ok"})
                return
            self._send_json(404, {"error": "stub route not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except ValueError:
                body = {}
            if not isinstance(body, dict):
                body = {}
            _dispatch_stub_post(self, state, urlparse(self.path).path, body)

    return _StubHandler


def _stub_embeddings(handler: Any, state: _StubOpenAIState, body: dict[str, Any]) -> None:
    state.record("embedding_calls")
    raw_input = body.get("input")
    if isinstance(raw_input, str):
        texts = [raw_input]
    elif isinstance(raw_input, list):
        texts = [str(item) for item in raw_input]
    else:
        texts = []
    data = [
        {"object": "embedding", "index": i, "embedding": _embed_stub_vector(text)}
        for i, text in enumerate(texts)
    ]
    handler._send_json(
        200,
        {
            "object": "list",
            "data": data,
            "model": body.get("model", "stub-embedding"),
            "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)},
        },
    )


def _stub_chat_completions(handler: Any, state: _StubOpenAIState, body: dict[str, Any]) -> None:
    state.record("chat_calls")
    content = state.cited_answer_json()
    if body.get("stream"):
        handler._send_bytes(200, "text/event-stream", _stream_sse_body(content))
        return
    handler._send_json(
        200,
        {
            "id": "chatcmpl-verify",
            "object": "chat.completion",
            "created": 0,
            "model": "stub-llm",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
        },
    )


def _stub_rerank(handler: Any, state: _StubOpenAIState, body: dict[str, Any]) -> None:
    state.record("rerank_calls")
    documents = body.get("documents")
    count = len(documents) if isinstance(documents, list) else 0
    results = [
        {"index": i, "relevance_score": round(0.9 - i * 0.01, 4)} for i in range(count)
    ]
    handler._send_json(200, {"results": results})


def _dispatch_stub_post(
    handler: Any,
    state: _StubOpenAIState,
    path: str,
    body: dict[str, Any],
) -> None:
    if path.endswith("/embeddings"):
        _stub_embeddings(handler, state, body)
    elif path.endswith("/chat/completions"):
        _stub_chat_completions(handler, state, body)
    elif path.endswith("/rerank"):
        _stub_rerank(handler, state, body)
    else:
        handler._send_json(404, {"error": f"stub route not found: {path}"})


class _StubOpenAIServer:
    """Threaded local HTTP server replacing only the external OpenAI/OpenRouter wire API."""

    def __init__(self, state: _StubOpenAIState) -> None:
        self.state = state
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_stub_handler(state))
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> _StubOpenAIServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        _ = (exc_type, exc, tb)
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def _hardened_rag_exe() -> str:
    candidate = pathlib.Path(sys.executable).with_name("hardened-rag")
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("hardened-rag")
    if found:
        return found
    raise RuntimeError(
        "hardened-rag console script not found; run this harness via `uv run --extra ui python ...`"
    )


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _live_env(
    database_url: str,
    stub_base_url: str,
    *,
    parse_cache_dir: pathlib.Path,
    chainlit_app_root: pathlib.Path | None = None,
    per_session_limit: int = 15,
    daily_global_budget: int = 150,
) -> dict[str, str]:
    """Env for live CLI/serve subprocesses; every provider endpoint points at the stub."""
    env = os.environ.copy()
    env.update(
        {
            "DATABASE_URL": database_url,
            "OPENAI_API_KEY": "verify-stub-key",
            "OPENAI_BASE_URL": stub_base_url,
            "EMBEDDING_API_KEY": "verify-stub-key",
            "EMBEDDING_BASE_URL": stub_base_url,
            "EMBEDDING_MODEL": "stub-embedding",
            "EMBEDDING_DIMENSIONS": str(VECTOR_DIMENSIONS),
            "LLM_MODEL": "stub-llm",
            "FALLBACK_LLM_MODELS": "",
            "JUDGE_API_KEY": "",
            "JUDGE_BASE_URL": "",
            "JUDGE_MODEL": "",
            "VLM_API_KEY": "",
            "VLM_BASE_URL": "",
            "VLM_MODEL": "",
            "QUERY_VLM_MODEL": "",
            "RERANK_API_KEY": "",
            "RERANK_BASE_URL": "",
            "RERANK_MODEL": "",
            "PDF_SOURCE_DIR": "",
            "PARSE_CACHE_DIR": str(parse_cache_dir),
            "MAGIC_TOKEN": _VERIFY_MAGIC_TOKEN,
            "SESSION_SECRET": _VERIFY_SESSION_SECRET,
            "PER_SESSION_LIMIT": str(per_session_limit),
            "PER_SESSION_WINDOW_SECONDS": "600",
            "DAILY_GLOBAL_BUDGET": str(daily_global_budget),
        }
    )
    if chainlit_app_root is not None:
        env["CHAINLIT_APP_ROOT"] = str(chainlit_app_root)
        env["CHAINLIT_AUTH_SECRET"] = _VERIFY_CHAINLIT_JWT_SECRET
    return env


async def _run_cli(
    args: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout_seconds: float = 90.0,
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        _hardened_rag_exe(),
        *args,
        cwd=str(_REPO_ROOT),
        env=dict(env),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    code = proc.returncode if proc.returncode is not None else -1
    return code, stdout_b.decode("utf-8", errors="replace"), stderr_b.decode(
        "utf-8", errors="replace"
    )


def _read_tail(path: pathlib.Path, limit: int = 2000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-limit:]
    except OSError:
        return "<no log>"


async def _start_serve(
    *,
    port: int,
    env: Mapping[str, str],
    log_path: pathlib.Path,
    with_ui: bool,
) -> asyncio.subprocess.Process:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    args = ["serve", "--host", "127.0.0.1", "--port", str(port)]
    if not with_ui:
        args.append("--no-ui")
    with log_path.open("wb") as log_file:
        return await asyncio.create_subprocess_exec(
            _hardened_rag_exe(),
            *args,
            cwd=str(_REPO_ROOT),
            env=dict(env),
            stdout=log_file,
            stderr=asyncio.subprocess.STDOUT,
        )


async def _stop_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=10.0)
    except TimeoutError:
        proc.kill()
        await proc.wait()


async def _wait_for_ready(
    base_url: str,
    proc: asyncio.subprocess.Process,
    log_path: pathlib.Path,
    timeout_seconds: float = 45.0,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    async with httpx.AsyncClient(base_url=base_url, timeout=2.0) as client:
        while time.monotonic() < deadline:
            if proc.returncode is not None:
                raise RuntimeError(
                    f"serve exited early (code {proc.returncode}): "
                    f"{_read_tail(log_path, 60000)}"
                )
            with contextlib.suppress(httpx.HTTPError):
                resp = await client.get("/healthz")
                if resp.status_code == 200:
                    return
            await asyncio.sleep(0.25)
    raise RuntimeError(f"serve did not become ready within {timeout_seconds:.0f}s: {_read_tail(log_path)}")


def _cookie_value(response: httpx.Response, name: str) -> str:
    for header in response.headers.get_list("set-cookie"):
        for part in header.split(";"):
            key, sep, value = part.strip().partition("=")
            if sep and key == name and value:
                return value
    raise RuntimeError(f"Expected Set-Cookie {name} on HTTP {response.status_code}")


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


async def _prove_quarantine_fk(pool: AsyncConnectionPool[Any], provider: _DeterministicProvider) -> dict[str, Any]:
    pages = {
        "verify_bad": [
            ExtractedRawPage(page_number=1, markdown="   ", parser_used="docling"),
            ExtractedRawPage(
                page_number=2,
                markdown="Corrupted " + ("�" * 20) + " financial text.",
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
            "SELECT staging_id FROM doc_staging "
            "WHERE profile = %s AND domain = %s AND doc_id = %s AND status = 'QUARANTINED' "
            "LIMIT 1",
            ("v3_hardened", "finance", "verify_bad"),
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


async def _seed_verify_10k(
    pool: AsyncConnectionPool[Any],
    provider: _DeterministicProvider,
) -> Corpus:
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
    return corpus


async def _seed_verify_health(
    pool: AsyncConnectionPool[Any],
    provider: _DeterministicProvider,
) -> Corpus:
    health_md = (
        "## Clinical Trial Efficacy\n\n"
        "Phase III oncology cohort outcomes demonstrated 78.5% progression-free survival "
        "across 420 enrolled patients with manageable toxicity profiles."
    )
    corpus = Corpus(
        pool,
        provider,
        profile=PROFILES[ProfileName.V3_HARDENED],
        extractor=_StaticExtractor(
            {"verify_health": [ExtractedRawPage(page_number=1, markdown=health_md, parser_used="docling")]}
        ),
    )
    await corpus.ensure_ready()
    source = PdfSource(
        doc_id=DocId("verify_health"),
        domain=DomainId("healthcare"),
        raw_bytes=b"%PDF-health-v1",
    )
    await corpus.ingest([source], force_reingest=True)
    return corpus


async def _prove_hybrid_refusal(pool: AsyncConnectionPool[Any], provider: _DeterministicProvider) -> dict[str, Any]:
    corpus = await _seed_verify_10k(pool, provider)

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


async def _prove_idempotent_reingest(pool: AsyncConnectionPool[Any], provider: _DeterministicProvider) -> dict[str, Any]:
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


async def _prove_web_auth_and_sse(
    pool: AsyncConnectionPool[Any],
    provider: _DeterministicProvider,
) -> dict[str, Any]:
    corpus = Corpus(
        pool,
        provider,
        profile=PROFILES[ProfileName.V3_HARDENED],
        extractor=_StaticExtractor({}),
    )
    await corpus.ensure_ready()
    engine = QueryEngine(corpus, provider)
    gate = AccessGate(
        AccessPolicy(
            magic_token="verify-magic-token-12345",
            hmac_secret="v" * 32,
            per_session_limit=2,
            daily_global_budget=10,
        )
    )
    app = create_app(engine=engine, gate=gate)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://verify.local") as client:
        health = await client.get("/healthz")
        _require(health.status_code == 200, f"Expected /healthz 200, got {health.status_code}")

        spoof = await client.get("/api/me", headers={"X-Authenticated-User": "spoofed_admin"})
        _require(spoof.status_code == 401, f"Expected spoofed header 401, got {spoof.status_code}")

        login = await client.get(
            "/api/me?token=verify-magic-token-12345",
            follow_redirects=False,
        )
        _require(login.status_code == 303, f"Expected magic link 303, got {login.status_code}")
        _require(COOKIE_NAME in login.headers.get("set-cookie", ""), "Expected session cookie")

        in_dom = await client.post(
            "/api/query",
            json={"query": "What was Cloud operating margin?", "doc_id": "verify_10k"},
        )
        _require(in_dom.status_code == 200, f"Expected in-domain SSE 200, got {in_dom.status_code}")
        _require("event: retrieval" in in_dom.text, "Expected SSE retrieval event")
        _require("event: delta" in in_dom.text, "Expected SSE delta event")
        _require("event: answer" in in_dom.text, "Expected SSE answer event")

        calls_before_ood = provider.stream_calls
        ood = await client.post(
            "/api/query",
            json={"query": "How do I bake sourdough bread?", "doc_id": "verify_10k"},
        )
        _require(ood.status_code == 200, f"Expected OOD SSE 200, got {ood.status_code}")
        _require("event: retrieval" in ood.text, "Expected SSE retrieval event on OOD")
        _require("event: refused" in ood.text, "Expected SSE refused event")
        _require(provider.stream_calls == calls_before_ood, "OOD SSE must not invoke LLM")

        limited = await client.post("/api/query", json={"query": "Third turn"})
        _require(limited.status_code == 429, f"Expected 429 rate limit, got {limited.status_code}")
        _require("retry-after" in limited.headers, "Expected Retry-After header on 429")

    return {
        "passed": True,
        "spoof_status": spoof.status_code,
        "magic_link_status": login.status_code,
        "sse_in_domain_has_answer": True,
        "sse_ood_refused_with_zero_llm": True,
        "rate_limit_status": limited.status_code,
    }


async def _prove_cli_flow(
    pool: AsyncConnectionPool[Any],
    database_url: str,
    scratch_dir: pathlib.Path,
) -> dict[str, Any]:
    scratch = scratch_dir / "cli-flow"
    pdf_dir = scratch / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    answer = "Cloud segment operating margin was 31.4% in FY2024."
    state = _StubOpenAIState(
        doc_id="cli_report",
        page_number=1,
        quote=answer,
        answer=answer,
    )

    import pymupdf

    pdf_path = pdf_dir / "cli_report.pdf"
    pdf_doc = pymupdf.open()
    try:
        page = pdf_doc.new_page()
        page.insert_text((72, 72), answer, fontsize=12)
        page.insert_text(
            (72, 96), "Enterprise segment operating margin was 22.1% in FY2024.", fontsize=12
        )
        pdf_doc.save(str(pdf_path))
    finally:
        pdf_doc.close()

    with _StubOpenAIServer(state) as stub:
        env = _live_env(database_url, stub.base_url, parse_cache_dir=scratch / "parse_cache")
        ingest_args = [
            "ingest",
            str(pdf_path),
            "--domain",
            "finance",
            "--profile",
            "v3_hardened",
            "--no-vlm",
        ]
        if importlib.util.find_spec("docling") is None:
            ingest_args.append("--allow-fallback-parser")
        ingest_rc, ingest_out, ingest_err = await _run_cli(ingest_args, env=env)
        _require(
            ingest_rc == 0,
            f"CLI ingest failed ({ingest_rc}): {(ingest_err or ingest_out).strip()[-500:]}",
        )
        ingest_summary = json.loads(ingest_out)
        _require(
            ingest_summary.get("total_indexed_pages", 0) >= 1,
            f"CLI ingest indexed no pages: {ingest_summary}",
        )
        documents = ingest_summary.get("documents") or []
        _require(
            bool(documents and documents[0].get("doc_id") == "cli_report"),
            f"CLI ingest summary missing cli_report: {ingest_summary}",
        )
        _require(
            documents[0].get("skipped_idempotent") is False,
            "First CLI ingest must not be skipped",
        )

        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT count(*) FROM document_chunks
                WHERE profile = 'v3_hardened' AND domain = 'finance' AND doc_id = 'cli_report'
                """
            )
            count_row = await cur.fetchone()
        chunk_count = int(count_row[0]) if count_row else 0
        _require(chunk_count >= 1, f"Expected indexed rows for cli_report, got {chunk_count}")

        reingest_rc, reingest_out, reingest_err = await _run_cli(ingest_args, env=env)
        _require(
            reingest_rc == 0,
            f"CLI re-ingest failed ({reingest_rc}): {(reingest_err or reingest_out).strip()[-500:]}",
        )
        reingest_summary = json.loads(reingest_out)
        reingest_docs = reingest_summary.get("documents") or []
        _require(
            bool(
                reingest_summary.get("total_indexed_pages") == 0
                and reingest_docs
                and reingest_docs[0].get("skipped_idempotent") is True
            ),
            f"Expected idempotent skip on second CLI ingest: {reingest_summary}",
        )

        dataset_path = scratch / "eval_cases.jsonl"
        dataset_path.write_text(
            json.dumps(
                {
                    "case_id": "cli_case_1",
                    "query": "What was Cloud operating margin?",
                    "domain": "finance",
                    "doc_id": "cli_report",
                    "expected_pages": [1],
                    "reference_answer": answer,
                    "answer_type": "text_only",
                    "question_type": "factual",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        eval_rc, eval_out, eval_err = await _run_cli(
            [
                "eval",
                "--dataset",
                str(dataset_path),
                "--profiles",
                "v3_hardened",
                "--top-k",
                "2",
                "--limit",
                "1",
                "--no-judge",
                "--no-rerank",
                "--no-query-vlm",
                "--concurrency",
                "1",
            ],
            env=env,
        )
        _require(
            eval_rc == 0,
            f"CLI eval failed ({eval_rc}): {(eval_err or eval_out).strip()[-500:]}",
        )
        _require(
            "v3_hardened" in eval_out and "Error:" not in eval_out,
            f"CLI eval output missing v3_hardened results: {eval_out[:500]}",
        )
        eval_chat_calls = state.chat_call_count
        _require(
            eval_chat_calls >= 1,
            f"CLI eval did not invoke the generator stub (chat_calls={eval_chat_calls})",
        )

        serve_port = _free_tcp_port()
        serve_base = f"http://127.0.0.1:{serve_port}"
        serve_log = scratch / "serve.log"
        serve_proc = await _start_serve(
            port=serve_port, env=env, log_path=serve_log, with_ui=False
        )
        try:
            await _wait_for_ready(serve_base, serve_proc, serve_log)
            async with httpx.AsyncClient(base_url=serve_base, timeout=20.0) as client:
                unauth = await client.get("/api/me")
                _require(
                    unauth.status_code == 401,
                    f"Expected live serve /api/me 401, got {unauth.status_code}",
                )
                login = await client.get(f"/api/me?token={_VERIFY_MAGIC_TOKEN}")
                _require(
                    login.status_code == 303,
                    f"Expected live serve magic link 303, got {login.status_code}",
                )
                auth_headers = {"Cookie": f"{COOKIE_NAME}={_cookie_value(login, COOKIE_NAME)}"}

                calls_before_serve_query = state.chat_call_count
                answered = await client.post(
                    "/api/query",
                    headers=auth_headers,
                    json={"query": "What was Cloud operating margin?", "domain": "finance"},
                )
                _require(
                    answered.status_code == 200,
                    f"Expected live serve SSE 200, got {answered.status_code}",
                )
                _require("event: retrieval" in answered.text, "Expected live serve retrieval event")
                _require(
                    "event: answer" in answered.text and "31.4%" in answered.text,
                    "Expected live serve answer event with 31.4%",
                )
                calls_after_serve_answer = state.chat_call_count
                _require(
                    calls_after_serve_answer > calls_before_serve_query,
                    "Expected live serve in-domain query to call generator stub",
                )
                refused = await client.post(
                    "/api/query",
                    headers=auth_headers,
                    json={"query": "How do I bake sourdough bread at home?", "domain": "finance"},
                )
                _require(
                    refused.status_code == 200,
                    f"Expected live serve OOD SSE 200, got {refused.status_code}",
                )
                _require("event: refused" in refused.text, "Expected live serve refused event")
                _require(
                    state.chat_call_count == calls_after_serve_answer,
                    "Live serve OOD query must not call generator stub",
                )
        finally:
            await _stop_process(serve_proc)

    return {
        "passed": True,
        "pdf_bytes": pdf_path.stat().st_size,
        "ingest_exit_code": ingest_rc,
        "ingest_indexed_pages": ingest_summary["total_indexed_pages"],
        "ingest_quarantined_pages": ingest_summary["total_quarantined_pages"],
        "db_chunks_cli_report": chunk_count,
        "reingest_skipped_idempotent": True,
        "eval_exit_code": eval_rc,
        "eval_chat_completion_calls": eval_chat_calls,
        "serve_ready": True,
        "serve_sse_answered": True,
        "serve_sse_ood_refused": True,
        "serve_llm_calls_on_ood": 0,
    }


def _chainlit_message_payload(content: str) -> dict[str, Any]:
    return {
        "message": {
            "id": str(uuid4()),
            "threadId": None,
            "parentId": None,
            "createdAt": datetime.now(UTC).isoformat(),
            "output": content,
            "name": "user",
            "type": "user_message",
            "language": None,
            "streaming": False,
            "isError": False,
            "metadata": {},
            "command": None,
            "modes": None,
        },
        "fileReferences": [],
    }


async def _wait_for_socket_event(
    events: Sequence[tuple[str, Any]],
    predicate: Callable[[str, Any], bool],
    *,
    timeout_seconds: float = 30.0,
) -> tuple[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    while True:
        for name, data in events:
            if predicate(name, data):
                return name, data
        if time.monotonic() >= deadline:
            names = [name for name, _ in events]
            raise RuntimeError(f"Timed out waiting for Chainlit socket event; captured={names}")
        await asyncio.sleep(0.05)


async def _open_chainlit_socket(
    socketio_mod: Any,
    client: httpx.AsyncClient,
    base_url: str,
    *,
    chat_profile: str | None,
) -> tuple[Any, list[tuple[str, Any]], str, str, str]:
    login = await client.get(f"/api/me?token={_VERIFY_MAGIC_TOKEN}")
    _require(
        login.status_code == 303,
        f"Expected magic link 303, got {login.status_code}",
    )
    rag_cookie = f"{COOKIE_NAME}={_cookie_value(login, COOKIE_NAME)}"
    jwt_resp = await client.post("/chat/auth/header", headers={"Cookie": rag_cookie})
    _require(
        jwt_resp.status_code == 200,
        f"Expected /chat/auth/header 200, got {jwt_resp.status_code}: {jwt_resp.text[:300]}",
    )
    access_token = _cookie_value(jwt_resp, "access_token")
    events: list[tuple[str, Any]] = []

    def _capture(event_name: str) -> Callable[..., None]:
        def _handler(*args: Any) -> None:
            events.append((event_name, args[0] if len(args) == 1 else list(args)))

        return _handler

    sio = socketio_mod.AsyncClient(reconnection=False, logger=False, engineio_logger=False)
    for event_name in (
        "new_message",
        "update_message",
        "stream_start",
        "stream_token",
        "element",
        "task_start",
        "task_end",
    ):
        sio.on(event_name, _capture(event_name))

    session_id = uuid4().hex
    await sio.connect(
        base_url,
        headers={"Cookie": f"{rag_cookie}; access_token={access_token}"},
        auth={
            "sessionId": session_id,
            "clientType": "webapp",
            "userEnv": None,
            "chatProfile": chat_profile,
            "threadId": None,
        },
        transports=["websocket"],
        socketio_path="/chat/ws/socket.io",
        wait_timeout=20,
    )
    await sio.emit("connection_successful")
    return sio, events, rag_cookie, access_token, session_id


async def _prove_chainlit_ui(
    pool: AsyncConnectionPool[Any],
    database_url: str,
    scratch_dir: pathlib.Path,
    provider: _DeterministicProvider,
) -> dict[str, Any]:
    try:
        socketio: Any = importlib.import_module("socketio")
    except ImportError as exc:
        raise RuntimeError(
            "Chainlit UI verification needs the optional ui extra: run "
            "`uv sync --frozen --extra ui` and invoke the harness via "
            "`uv run --extra ui python ...`"
        ) from exc

    await _seed_verify_10k(pool, provider)
    await _seed_verify_health(pool, provider)

    scratch = scratch_dir / "chainlit-ui"
    chainlit_app_root = scratch / "chainlit_app"
    chainlit_app_root.mkdir(parents=True, exist_ok=True)
    answer_text = "Cloud segment operating margin was 31.4% in FY2024."
    state = _StubOpenAIState(
        doc_id="verify_10k",
        page_number=1,
        quote="Cloud | 31.4%",
        answer=answer_text,
    )
    with _StubOpenAIServer(state) as stub:
        port = _free_tcp_port()
        base_url = f"http://127.0.0.1:{port}"
        log_path = scratch / "serve.log"
        env = _live_env(
            database_url,
            stub.base_url,
            parse_cache_dir=scratch / "parse_cache",
            chainlit_app_root=chainlit_app_root,
            per_session_limit=2,
            daily_global_budget=10,
        )
        serve_proc = await _start_serve(port=port, env=env, log_path=log_path, with_ui=True)
        sockets: list[Any] = []
        events: list[tuple[str, Any]] = []
        failed = False
        try:
            await _wait_for_ready(base_url, serve_proc, log_path)
            async with httpx.AsyncClient(base_url=base_url, timeout=20.0) as client:
                no_auth_me = await client.get("/api/me")
                _require(
                    no_auth_me.status_code == 401,
                    f"Expected /api/me 401, got {no_auth_me.status_code}",
                )
                no_auth_chat = await client.get("/chat")
                _require(
                    no_auth_chat.status_code == 401,
                    f"Expected /chat 401 without session cookie, got {no_auth_chat.status_code}",
                )
                login = await client.get(f"/api/me?token={_VERIFY_MAGIC_TOKEN}")
                _require(
                    login.status_code == 303,
                    f"Expected magic link 303, got {login.status_code}",
                )
                rag_cookie = f"{COOKIE_NAME}={_cookie_value(login, COOKIE_NAME)}"
                auth_headers = {"Cookie": rag_cookie}

                shell = await client.get("/chat", headers=auth_headers, follow_redirects=True)
                _require(
                    shell.status_code == 200,
                    f"Expected /chat 200, got {shell.status_code} "
                    f"(location={shell.headers.get('location')})",
                )
                _require(
                    "text/html" in shell.headers.get("content-type", ""),
                    f"Expected HTML shell at /chat, got {shell.headers.get('content-type')}",
                )

                jwt_resp = await client.post("/chat/auth/header", headers=auth_headers)
                _require(
                    jwt_resp.status_code == 200,
                    f"Expected /chat/auth/header 200, got {jwt_resp.status_code}: "
                    f"{jwt_resp.text[:300]}",
                )
                access_token = _cookie_value(jwt_resp, "access_token")
                chainlit_headers = {
                    "Cookie": f"{rag_cookie}; access_token={access_token}",
                }

                auth_config_resp = await client.get(
                    "/chat/auth/config", headers=chainlit_headers
                )
                _require(
                    auth_config_resp.status_code == 200,
                    f"Expected /chat/auth/config 200, got {auth_config_resp.status_code}",
                )
                auth_config = auth_config_resp.json()
                _require(
                    auth_config.get("requireLogin") is True
                    and auth_config.get("headerAuth") is True,
                    f"Expected Chainlit header auth enabled: {auth_config}",
                )

                settings_resp = await client.get(
                    "/chat/project/settings", headers=chainlit_headers
                )
                _require(
                    settings_resp.status_code == 200,
                    f"Expected /chat/project/settings 200, got {settings_resp.status_code}: "
                    f"{settings_resp.text[:300]}",
                )
                settings = settings_resp.json()
                raw_profiles = settings.get("chatProfiles")
                chat_profiles = (
                    [item for item in raw_profiles if isinstance(item, dict)]
                    if isinstance(raw_profiles, list)
                    else []
                )
                chat_profile_names = [str(item.get("name")) for item in chat_profiles]
                _require(
                    chat_profile_names == ["finance", "healthcare", "all"],
                    f"Unexpected Chainlit chatProfiles: {chat_profiles}",
                )
                finance_profile = next(
                    (item for item in chat_profiles if item.get("name") == "finance"),
                    None,
                )
                _require(
                    finance_profile is not None and finance_profile.get("default") is True,
                    f"Expected finance chatProfile to be default: {chat_profiles}",
                )
                raw_starters = settings.get("starters")
                starter_labels = (
                    [str(item.get("label")) for item in raw_starters if isinstance(item, dict)]
                    if isinstance(raw_starters, list)
                    else []
                )
                _require(
                    starter_labels
                    == ["Table Extraction", "Out-of-Domain Refusal", "Cross-Page Citation"],
                    f"Unexpected Chainlit starters: {starter_labels}",
                )

                def _capture(event_name: str) -> Callable[..., None]:
                    def _handler(*args: Any) -> None:
                        events.append((event_name, args[0] if len(args) == 1 else list(args)))

                    return _handler

                sio = socketio.AsyncClient(
                    reconnection=False, logger=False, engineio_logger=False
                )
                sockets.append(sio)
                for event_name in (
                    "new_message",
                    "update_message",
                    "stream_start",
                    "stream_token",
                    "element",
                    "task_start",
                    "task_end",
                ):
                    sio.on(event_name, _capture(event_name))

                session_id = uuid4().hex
                await sio.connect(
                    base_url,
                    headers={"Cookie": f"{rag_cookie}; access_token={access_token}"},
                    auth={
                        "sessionId": session_id,
                        "clientType": "webapp",
                        "userEnv": None,
                        "chatProfile": None,
                        "threadId": None,
                    },
                    transports=["websocket"],
                    socketio_path="/chat/ws/socket.io",
                    wait_timeout=20,
                )
                await sio.emit("connection_successful")

                await sio.emit(
                    "client_message",
                    _chainlit_message_payload("What was Cloud operating margin?"),
                )
                _, answer_step = await _wait_for_socket_event(
                    events,
                    lambda name, data: name == "update_message"
                    and isinstance(data, dict)
                    and data.get("output") == answer_text,
                )
                answer_message_id = str(answer_step.get("id", ""))
                stream_event_names = [
                    name
                    for name, data in events
                    if name in ("stream_start", "stream_token")
                    and isinstance(data, dict)
                    and data.get("id") == answer_message_id
                ]
                _require(
                    bool(stream_event_names),
                    "Expected Chainlit stream_start/stream_token events for the answer",
                )

                _, element_data = await _wait_for_socket_event(
                    events,
                    lambda name, data: name == "element"
                    and isinstance(data, dict)
                    and data.get("forId") == answer_message_id
                    and data.get("name") == "[1] verify_10k p.1",
                )
                _require(
                    element_data.get("type") == "text"
                    and element_data.get("display") == "inline",
                    f"Unexpected citation element: {element_data}",
                )
                element_key = str(element_data.get("chainlitKey", ""))
                _require(bool(element_key), f"Citation element missing chainlitKey: {element_data}")
                citation_headers = {
                    "Cookie": f"{rag_cookie}; access_token={access_token}",
                }
                citation_resp = await client.get(
                    f"/chat/project/file/{element_key}",
                    params={"session_id": session_id},
                    headers=citation_headers,
                )
                _require(
                    citation_resp.status_code == 200,
                    f"Expected citation card content 200, got {citation_resp.status_code}: "
                    f"{citation_resp.text[:300]}",
                )
                _require(
                    "**Source:** `verify_10k` — Page `1`" in citation_resp.text
                    and "Cloud | 31.4%" in citation_resp.text,
                    f"Unexpected citation card content: {citation_resp.text[:300]}",
                )

                calls_before_ood = state.chat_call_count
                await sio.emit(
                    "client_message",
                    _chainlit_message_payload("How do I bake a crusty sourdough loaf at home?"),
                )
                _, refused_step = await _wait_for_socket_event(
                    events,
                    lambda name, data: name in ("new_message", "update_message")
                    and isinstance(data, dict)
                    and str(data.get("output", "")).startswith("I cannot answer this question"),
                )
                _require(
                    state.chat_call_count == calls_before_ood,
                    "Chainlit OOD turn must not call generator stub",
                )

                calls_before_limit = state.chat_call_count
                await sio.emit(
                    "client_message",
                    _chainlit_message_payload("What was Enterprise segment operating margin?"),
                )
                _, limited_message = await _wait_for_socket_event(
                    events,
                    lambda name, data: name in ("new_message", "update_message")
                    and isinstance(data, dict)
                    and str(data.get("output", "")).startswith("Rate limit reached"),
                )
                _require(
                    state.chat_call_count == calls_before_limit,
                    "Chainlit rate-limited turn must not call generator stub",
                )

                sio_health, health_events, _, _, _ = await _open_chainlit_socket(
                    socketio, client, base_url, chat_profile="healthcare"
                )
                sockets.append(sio_health)
                calls_before_health = state.chat_call_count
                await sio_health.emit(
                    "client_message",
                    _chainlit_message_payload("What was Cloud operating margin?"),
                )
                await _wait_for_socket_event(
                    health_events,
                    lambda name, data: name in ("new_message", "update_message")
                    and isinstance(data, dict)
                    and str(data.get("output", "")).startswith("I cannot answer this question"),
                )
                _require(
                    state.chat_call_count == calls_before_health,
                    "Healthcare-scoped finance query must refuse without calling generator stub",
                )

                sio_all, all_events, _, _, _ = await _open_chainlit_socket(
                    socketio, client, base_url, chat_profile="all"
                )
                sockets.append(sio_all)
                await sio_all.emit(
                    "client_message",
                    _chainlit_message_payload("What was Cloud operating margin?"),
                )
                _, all_answer_step = await _wait_for_socket_event(
                    all_events,
                    lambda name, data: name == "update_message"
                    and isinstance(data, dict)
                    and "31.4%" in str(data.get("output", "")),
                )
                _require(
                    "31.4%" in str(all_answer_step.get("output", "")),
                    f"Expected All Domains profile to answer with 31.4%: {all_answer_step}",
                )

        except BaseException:
            failed = True
            raise
        finally:
            for sock in sockets:
                with contextlib.suppress(Exception):
                    await sock.disconnect()
            await _stop_process(serve_proc)
            if failed:
                sys.stderr.write(f"--- chainlit serve log ---\n{_read_tail(log_path, 12000)}\n")

    event_sequence = [name for name, _ in events]
    return {
        "passed": True,
        "anonymous_api_me_status": 401,
        "anonymous_chat_status": 401,
        "chat_shell_status": 200,
        "chainlit_require_login": True,
        "chainlit_header_auth": True,
        "chat_profile_names": chat_profile_names,
        "starter_labels": starter_labels,
        "chainlit_jwt_exchange_status": 200,
        "socket_connected": True,
        "answer_message_id": answer_message_id,
        "stream_events_for_answer": stream_event_names,
        "retrieval_step_events": [
            name
            for name, data in events
            if name in ("new_message", "update_message")
            and isinstance(data, dict)
            and data.get("name") == "Retrieval & Guardrail"
        ],
        "citation_element": {
            "name": element_data.get("name"),
            "type": element_data.get("type"),
            "display": element_data.get("display"),
            "content_http_status": citation_resp.status_code,
            "content_contains_quote": "Cloud | 31.4%" in citation_resp.text,
        },
        "ood_refusal_message": str(refused_step.get("output", "")),
        "llm_calls_on_ood": 0,
        "rate_limit_message": str(limited_message.get("output", "")),
        "switched_domain_refused": True,
        "all_domains_answered": True,
        "event_sequence": event_sequence,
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
    with tempfile.TemporaryDirectory(prefix="verify-hardened-doc-rag-") as tmp:
        scratch_dir = pathlib.Path(tmp)
        async with AsyncConnectionPool(conninfo=database_url, open=False) as pool:
            await pool.open()
            if mode in ("quarantine-fk", "full"):
                results["checks"]["quarantine_fk"] = await _prove_quarantine_fk(pool, provider)
            if mode in ("hybrid-refusal", "full"):
                results["checks"]["hybrid_refusal"] = await _prove_hybrid_refusal(pool, provider)
            if mode in ("idempotent-reingest", "full"):
                results["checks"]["idempotent_reingest"] = await _prove_idempotent_reingest(pool, provider)
            if mode in ("web-sse", "full"):
                if mode == "web-sse":
                    await _prove_hybrid_refusal(pool, provider)
                results["checks"]["web_sse"] = await _prove_web_auth_and_sse(pool, provider)
            if mode in ("cli-flow", "full"):
                results["checks"]["cli_flow"] = await _prove_cli_flow(pool, database_url, scratch_dir)
            if mode in ("chainlit-ui", "full"):
                results["checks"]["chainlit_ui"] = await _prove_chainlit_ui(
                    pool, database_url, scratch_dir, provider
                )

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
        choices=[
            "doctor",
            "quarantine-fk",
            "hybrid-refusal",
            "idempotent-reingest",
            "web-sse",
            "cli-flow",
            "chainlit-ui",
            "full",
        ],
        default="full",
    )
    parser.add_argument("--evidence-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    database_url = os.environ.get(
        "DATABASE_URL",
        "postgresql://rag:rag_dev_password@localhost:55432/hardened_doc_rag",
    )
    return asyncio.run(_run(args.mode, database_url, args.evidence_dir))


if __name__ == "__main__":
    sys.exit(main())
