---
name: verify-hardened-doc-rag
description: "Project-local self-harness for hardened-doc-rag (Core + Docker PostgreSQL 16 + FastAPI Web/SSE + CLI live flow + Chainlit UI socket flow). Use when proving schema quarantine FK enforcement, idempotent ingestion/re-ingestion, single-CTE hybrid retrieval, deterministic refusal gating, Magic Link SSE/rate-limit enforcement, live CLI `ingest`/`eval`/`serve`, or the mounted Chainlit UI streaming, citation-card, refusal, and rate-limit experience against a real Postgres container."
---

# Verify `hardened-doc-rag` (Core + Docker Postgres + Web/SSE + CLI + Chainlit UI)

Drives `hardened-doc-rag`'s core domain modules (`Corpus`, `QueryEngine`, `AccessGate`), the FastAPI HTTP/SSE layer (`web.py`), the real `hardened-rag` CLI subprocesses (`ingest`, `eval`, `serve`), and the mounted **Chainlit UI** (`chainlit_ui.py` over HTTP + Socket.IO) against a real **PostgreSQL 16 + `pgvector` + `tsvector`** instance started from [`docker-compose.yml`](../../../docker-compose.yml). Live runs isolate only the external OpenAI/OpenRouter HTTP boundary behind a deterministic local stub server — zero live provider network calls.

## Launch

Install dependencies including the optional Chainlit UI extra once (needed by `--mode chainlit-ui`; keep using `uv run --extra ui` so `uv` does not prune `chainlit` from the venv):

```bash
uv sync --frozen --extra ui
```

Start an isolated verification Postgres container (random host port or `POSTGRES_PORT=55432` so it never collides with a dev DB on `5432`):

```bash
COMPOSE_PROJECT_NAME=hardened-rag-verify \
POSTGRES_PORT=55432 \
docker compose up -d --wait postgres
```

Ready means `pg_isready` passes **and** `sql/schema.sql` has been applied (confirmed by Doctor below; `docker compose up -d --wait` waits for the healthcheck, and `Corpus.ensure_ready()` applies `sql/schema.sql` idempotently). Each live mode (`cli-flow`, `chainlit-ui`) also launches its own `hardened-rag serve` subprocess on a free ephemeral port and terminates it in `finally`; there is no long-running app server to manage manually.

## Doctor

Read-only check confirming the verification Postgres container is reachable, `pgvector` is installed, and the schema tables exist:

```bash
DATABASE_URL="postgresql://rag:rag_dev_password@localhost:55432/hardened_doc_rag" \
uv run --extra ui python .agents/skills/verify-hardened-doc-rag/scripts/verify_postgres.py --mode doctor
```

Expected exit code `0` and JSON `"status": "ok"` with `tables: ["doc_staging", "document_chunks"]`.

## Drive

Run any single feature or the full suite against the live container and write durable proof artifacts to an evidence directory **outside** the container volume and outside the repo:

```bash
EVIDENCE_DIR="/tmp/verify-hardened-doc-rag-evidence/$(date +%Y%m%d-%H%M%S)"
DATABASE_URL="postgresql://rag:rag_dev_password@localhost:55432/hardened_doc_rag" \
uv run --extra ui python .agents/skills/verify-hardened-doc-rag/scripts/verify_postgres.py \
  --mode full \
  --evidence-dir "$EVIDENCE_DIR"
```

Supported `--mode` values:
- `doctor` — read-only connectivity + `pgvector` + schema check
- `quarantine-fk` — proves `doc_staging` quarantine + raw SQL `INSERT` into `document_chunks` for a `QUARANTINED` page fails with PostgreSQL `ForeignKeyViolation` (`fk_chunks_indexed_staging`, SQLSTATE `23503`)
- `hybrid-refusal` — proves real `Corpus.ingest` + single-CTE `_HYBRID_SQL` retrieval + in-domain `AnsweredOutcome` + out-of-domain `RefusedOutcome` (0 LLM calls)
- `idempotent-reingest` — proves identical re-ingest skips idempotently, revised bytes cascade old chunks and re-hydrate MinHash LSH without self-quarantining, and identical bytes under a new `doc_id` route to `EXACT_DUPLICATE`
- `web-sse` — proves FastAPI `MagicLinkAuthMiddleware` header-spoof rejection, Magic Link cookie exchange, live Postgres-backed `/api/query` SSE streaming (`answer` + `refused`), and 429 rate-limit enforcement
- `cli-flow` — generates a PDF with PyMuPDF, runs the real `hardened-rag ingest` CLI twice (index then idempotent skip), runs `hardened-rag eval --profiles v3_hardened --no-judge --no-rerank --no-query-vlm`, then starts `hardened-rag serve --no-ui` and proves `/healthz`, `/api/me` auth, Magic Link 303, and `/api/query` SSE answers + refuses OOD with 0 generator calls
- `chainlit-ui` — seeds the finance table fixture, starts `hardened-rag serve` with Chainlit mounted at `/chat`, then proves: anonymous 401 on `/api/me` and `/chat`; Magic Link session cookie; `/chat` HTML shell; `/chat/auth/header` header-auth → `access_token` JWT cookie; `/chat/auth/config` (`requireLogin`, `headerAuth`); `/chat/project/settings` starters; Socket.IO `/chat/ws/socket.io` connect with both cookies; `client_message` → streamed tokens + `Retrieval & Guardrail` step + answer `update_message` + inline citation `element` whose persisted content is fetched from `/chat/project/file/{chainlitKey}`; out-of-domain refusal (`I cannot answer this question …`, 0 generator calls); third turn rate-limited (`Rate limit reached: …`, 0 generator calls)
- `full` — runs all six feature proofs (`quarantine-fk`, `hybrid-refusal`, `idempotent-reingest`, `web-sse`, `cli-flow`, `chainlit-ui`) and writes `proof.json` + `summary.md` into `--evidence-dir`

Live-mode isolation (built into the helper): each subprocess gets a stub `OPENAI_BASE_URL` / `EMBEDDING_BASE_URL` pointing at a local threaded HTTP server (`127.0.0.1:<ephemeral>`) implementing `/v1/embeddings`, `/v1/chat/completions` (SSE + JSON), and `/v1/rerank` with deterministic finance-keyword embeddings; `RERANK_API_KEY`, `VLM_*`, `QUERY_VLM_MODEL`, `JUDGE_*`, and `PDF_SOURCE_DIR` are blanked; `PARSE_CACHE_DIR` and `CHAINLIT_APP_ROOT` point into a temp scratch dir (so no `.chainlit/` is written to the repo); `MAGIC_TOKEN`, `SESSION_SECRET`, `CHAINLIT_AUTH_SECRET`, `PER_SESSION_LIMIT`, and `DAILY_GLOBAL_BUDGET` are fixed verification values.

## Evidence

Proof artifacts are written to `$EVIDENCE_DIR/proof.json` and `$EVIDENCE_DIR/summary.md` (only when `--evidence-dir` is passed).
Proof standards:
- Real PostgreSQL 16 + `pgvector` container (`sql/schema.sql`), never SQLite or mocked cursors.
- Exercise real user paths: CLI subprocesses (`hardened-rag ingest` / `eval` / `serve`), HTTP Magic Link auth, SSE streaming, and Chainlit's actual HTTP + Socket.IO wire protocol (auth exchange → `client_message` → `stream_token` / `update_message` / `element` → `/chat/project/file/{chainlitKey}`).
- Only the external provider HTTP boundary (OpenAI/OpenRouter) is stubbed, via a local HTTP server the real app code talks to over HTTP.
- Capture both the action and side effects: stub provider call counters (in-domain pair increments `chat_calls`, OOD adds `0`), Postgres chunk counts, SQLSTATE `23503`, SSE frame names, Socket.IO event sequence, citation card content, refusal text, and rate-limit message.

Stand-in boundary (verified locally with these substitutes; not yet verified against a live deployment):
- The repo's Docker PostgreSQL 16 container on an isolated compose project/port stands in for production Postgres.
- The local `_StubOpenAIServer` stands in for OpenAI/OpenRouter embeddings, chat-completions SSE, and rerank HTTP endpoints; model quality and live provider credentials/rate limits are not exercised.
- The harness-seeded `verify_10k` finance table fixture and the PyMuPDF-generated `cli_report.pdf` stand in for production ingested corpora.
- Fixed verification env values (`MAGIC_TOKEN`, `SESSION_SECRET`, `CHAINLIT_AUTH_SECRET`, `PER_SESSION_LIMIT=2`, `DAILY_GLOBAL_BUDGET=10`) and temp `CHAINLIT_APP_ROOT` / `PARSE_CACHE_DIR` stand in for deployment configuration; production defaults are not validated by the harness.

## Cleanup

Tear down **only** the verification compose project and its volume — never touch the default dev stack and never delete `$EVIDENCE_DIR`:

```bash
COMPOSE_PROJECT_NAME=hardened-rag-verify docker compose down -v
```

Never delete the whole `.chainlit/` directory — `.chainlit/config.toml` is tracked in git (it disables Chainlit's unsupported file upload). If a manual Chainlit run left untracked runtime artifacts there (e.g. `translations/`, `.langchain.db`), remove only those untracked files (`git clean -fdX .chainlit/`) or restore the config with `git checkout -- .chainlit/config.toml`; the harness itself keeps Chainlit state in its temp scratch dir. The harness terminates every `hardened-rag serve` child it spawns; never kill processes by name.

Confirm evidence survives teardown:

```bash
ls -la "$EVIDENCE_DIR/proof.json" "$EVIDENCE_DIR/summary.md"
```

## Helpers

- [scripts/verify_postgres.py](scripts/verify_postgres.py) — executable Python harness driving `Corpus`, `QueryEngine`, `AccessGate`, `web.py`, the real `hardened-rag` CLI, and the mounted Chainlit UI against live PostgreSQL 16.
- [features/README.md](features/README.md) — maintained feature map for all verified journeys.

The feature map rots as the app changes: re-run the relevant `--mode` (or `--mode full`) periodically and after changes to verified surfaces, and update feature files when journeys or gotchas change.
