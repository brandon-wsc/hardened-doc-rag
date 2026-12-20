# Feature: CLI Live Flow (`ingest` / `eval` / `serve`)

## Sub-features
- `hardened-rag ingest <pdf> --domain finance --profile v3_hardened --no-vlm --allow-fallback-parser`: extracts a real PDF (PyMuPDF-generated) via `Corpus.ingest`, writes rows to `document_chunks`
- Idempotent re-ingest: second `ingest` of the same PDF reports `skipped_idempotent: true` and `total_indexed_pages: 0`
- `hardened-rag eval --dataset <jsonl> --profiles v3_hardened --top-k 2 --limit 1 --no-judge --no-rerank --no-query-vlm --concurrency 1`: runs a real eval case through retrieval + generation
- `hardened-rag serve --host 127.0.0.1 --port <free> --no-ui`: `/healthz`, `/api/me` auth, Magic Link 303 + session cookie, `POST /api/query` SSE (in-domain `retrieval`/`answer`, OOD `refused` with 0 generator calls)

## How to get to it (user POV)
From the repo root with Postgres and `.env` configured, an operator runs `hardened-rag ingest report.pdf --domain finance --profile v3_hardened`, re-runs it (no-op), runs `hardened-rag eval --dataset cases.jsonl ...`, then runs `hardened-rag serve` and calls `GET /healthz`, `GET /api/me?token=<MAGIC_TOKEN>` (to get the `rag_demo_session` cookie), and `POST /api/query` with that cookie. Without Docling installed, add `--allow-fallback-parser` to use PyMuPDF+pdfplumber explicitly; `verify_postgres.py` adds that flag only when Docling is absent.

## Driving it with verify_postgres.py
```bash
DATABASE_URL="postgresql://rag:rag_dev_password@localhost:55432/hardened_doc_rag" \
uv run --extra ui python .agents/skills/verify-hardened-doc-rag/scripts/verify_postgres.py \
  --mode cli-flow \
  --evidence-dir /tmp/verify-hardened-doc-rag-evidence/cli-flow
```
Expected end state: `passed: true`, `ingest_exit_code: 0`, `ingest_indexed_pages: 1`, `db_chunks_cli_report: 1`, `reingest_skipped_idempotent: true`, `eval_exit_code: 0`, `eval_chat_completion_calls >= 1`, `serve_ready: true`, `serve_sse_answered: true`, `serve_sse_ood_refused: true`, `serve_llm_calls_on_ood: 0`.

## Gotchas
- This mode drives one PDF through `ingest`, `eval`, and `serve`; recursive discovery, `--failures-output`, stale output clearing, and `--fail-fast` wiring are covered by `tests/test_web_ui_cli.py`, and batch stop-on-failure behavior by `tests/test_core_invariants.py`.
- The repo `.env` points at real provider settings; the harness overrides env per subprocess (`OPENAI_BASE_URL`/`EMBEDDING_BASE_URL` → local stub HTTP server, blank `RERANK_*`/`VLM_*`/`JUDGE_*`/`PDF_SOURCE_DIR`, fixed `MAGIC_TOKEN`/`SESSION_SECRET`, temp `PARSE_CACHE_DIR`).
- Stub embedding heuristic: text containing "cloud", "operating margin", or "segment" maps near `e0` (in-domain); anything else maps to `e2` (OOD). Query/eval wording must include one of those terms.
- `hardened-rag` console script is resolved from the interpreter's venv (`sys.executable` sibling) with `shutil.which` fallback; invoke via `uv run --extra ui python` so the venv contains the script and the UI extra.
- The eval case JSONL supplies `query`, `domain`, `doc_id`, `expected_pages`; `--no-judge --no-rerank --no-query-vlm` keeps the stub boundary limited to embeddings + generation.
- `serve` is started on an ephemeral free port and terminated in `finally`; never reuse port `55432` for it.
