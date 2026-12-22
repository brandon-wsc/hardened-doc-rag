# hardened-doc-rag

Fault-tolerant PDF RAG system evaluated against `Salesforce/UniDoc-Bench`. It runs on Python 3.11-3.13 (`uv`), FastAPI with Pydantic v2, PostgreSQL (`pgvector` and `tsvector`), native OpenAI-compatible SDK calls, and Chainlit mounted at `/chat`.

## Documentation map

- [AGENTS.md](AGENTS.md) lists hard architectural boundaries and quick commands.
- [CONTEXT.md](CONTEXT.md) defines the domain glossary.
- [docs/adr/](docs/adr/) holds active architecture decision records.
- [docs/TESTING.md](docs/TESTING.md) describes unit tests, PostgreSQL integration tests, the live verification harness, and mechanical gates.

## Local development

1. Start PostgreSQL 16 with `pgvector`:

```bash
docker compose up -d postgres
```

2. Install Python dependencies including the Chainlit UI extra and Docling for local PDF ingestion:

```bash
uv sync --frozen --extra ui --extra docling
```

3. Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY`, `MAGIC_TOKEN`, `SESSION_SECRET`, and `CHAINLIT_AUTH_SECRET`:

```bash
cp .env.example .env
```

4. Ingest one PDF or a directory of PDFs:

```bash
uv run hardened-rag ingest path/to/pdfs --domain finance
```

Ingestion scans directories recursively by default, ignores dot-prefixed paths, and rejects duplicate PDF stems because they map to the same `doc_id`. Batch runs continue past per-document failures and print progress plus a JSON summary; use `--fail-fast` to stop on the first failure, `--no-recursive` to limit discovery to top-level PDFs, and `--failures-output <file>` to write a JSONL failures manifest. Without Docling installed, documents that require extraction fail fast unless you pass `--allow-fallback-parser` to use PyMuPDF and pdfplumber.

Re-ingesting an unchanged PDF skips already-terminal pages without re-indexing. Revised bytes for an existing document replace prior staged pages and indexed chunks after extraction runs, and an unavailable parser leaves prior indexed rows searchable. Dedup state hydrates lazily per profile and domain, and resetting a document evicts only that document's entries.

5. Start the FastAPI and Chainlit server:

```bash
uv run hardened-rag serve --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/login` or visit `http://127.0.0.1:8000/?token=<MAGIC_TOKEN>`.

## Test the container locally

Run the packaged Docker image against the local `postgres` service with the optional `app` profile:

```bash
docker compose --profile app up --build
```

The `app` service builds `Dockerfile`, connects to `postgres:5432`, loads `.env` if present, and exposes port `8000` (override with `APP_PORT`).

## Deploy to Neon and Cloudflare Containers

1. Create a Neon PostgreSQL database and copy its pooled connection string (`-pooler` host with `?sslmode=require`). Both pooled and direct Neon endpoints work because `make_db_pool` disables server-side prepared statements (`prepare_threshold=None`).

2. Ingest PDFs locally into Neon before serving traffic:

```bash
DATABASE_URL="postgresql://<user>:<password>@<endpoint>-pooler.<region>.aws.neon.tech/<db>?sslmode=require" \
  uv run hardened-rag ingest path/to/pdfs --domain finance
```

3. Configure required Cloudflare Worker secrets from `cloudflare/`:

```bash
cd cloudflare
npm install
npx wrangler secret put DATABASE_URL
npx wrangler secret put OPENAI_API_KEY
npx wrangler secret put MAGIC_TOKEN
npx wrangler secret put ACCESS_PASSWORD
npx wrangler secret put SESSION_SECRET
npx wrangler secret put CHAINLIT_AUTH_SECRET
```

4. Deploy the Worker and container image:

```bash
npx wrangler deploy
```

Non-secret defaults (`OPENAI_BASE_URL`, `LLM_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, `RERANK_MODEL`, `SECURE_COOKIES`, and rate limits) live in `cloudflare/wrangler.jsonc`.

## Deploy to GCP (Cloud Run + Cloud SQL)

GitHub Actions CD (`.github/workflows/deploy-gcp.yml`) builds `Dockerfile`, pushes to Artifact Registry (`asia-east1-docker.pkg.dev/hardened-doc-rag-bwsc/hardened-doc-rag/app`), and deploys to Cloud Run (`hardened-doc-rag`) on pushes to `release/v*` branches (or manual `workflow_dispatch`) using keyless Workload Identity Federation (OIDC).

- **Database:** Cloud SQL PostgreSQL 16 (`hardened-doc-rag-pg`, `pgvector` enabled) mounted via the Cloud SQL Auth Proxy Unix socket (`/cloudsql/hardened-doc-rag-bwsc:asia-east1:hardened-doc-rag-pg`).
- **Secrets:** `DATABASE_URL`, `OPENAI_API_KEY`, `MAGIC_TOKEN`, `ACCESS_PASSWORD`, `SESSION_SECRET`, and `CHAINLIT_AUTH_SECRET` are stored in GCP Secret Manager and mounted at runtime by `rag-runner`.
- **Instance scaling:** `--min-instances=0 --max-instances=1 --session-affinity` scales to zero when idle while preserving in-memory `AccessGate` quota counters and Chainlit WebSocket affinity.

## Operational notes

- `cloudflare/wrangler.jsonc` sets `max_instances` to `1`, and `cloudflare/src/index.ts` routes all HTTP, SSE, and WebSocket requests to the `"primary"` container instance. Keeping one instance preserves in-memory `AccessGate` quota counters and login throttle state.
- `RagContainer` sets `sleepAfter = "15m"`. In server mode, `make_db_pool` sets `min_size=0`, `max_idle=240.0`, `check=AsyncConnectionPool.check_connection`, and `prepare_threshold=None`. Idle connections close before Neon's 5-minute auto-suspend, and stale TLS sockets are replaced on checkout.
- `PDF_SOURCE_DIR` and query-time visual page inspection are optional in container deployments. When `PDF_SOURCE_DIR` is unset, queries answer from indexed Markdown chunks and tables in PostgreSQL without local PDF files.
- CLI artifact outputs (`ingest --failures-output`, `eval --output`, `eval --cases-output`) are cleared during option parsing so a failed run does not leave an old file behind; `--help` and parse errors before the output option leave existing files intact.
