# hardened-doc-rag

Production-grade, fault-tolerant PDF RAG system evaluated at **70,000-page scale** against `Salesforce/UniDoc-Bench` (all 8 domains: 6,435 PDFs, 70,027 pages, 95,468 chunks). Built with Python 3.11-3.13 (`uv`), FastAPI + Pydantic v2, PostgreSQL 16 (`pgvector` `halfvec(1536)` + `tsvector`), native OpenAI-compatible SDKs (no LangChain / LlamaIndex / PydanticAI), and Chainlit mounted at `/chat`.

## Why this repo exists

Most RAG demos optimize the happy path on 5 clean PDFs. This project focuses on **unhappy-path engineering** measured with reproducible ablations and an independent judge model (`mistralai/mistral-large-4-0`):

- **Quarantine before indexing:** Corrupted, empty, garbled, malformed-table, or duplicate pages route to `doc_staging` (`QUARANTINED`) with a reason. A composite PostgreSQL foreign key enforces that quarantined pages can never enter `document_chunks`.
- **Table- & context-preserving chunking:** Atomic Markdown pipe tables are never split mid-table, bound with hierarchical heading breadcrumbs, preceding captions/units, and trailing footnotes (`_pending_headings` avoids BM25 over-fragmentation).
- **Two-stage retrieval with deterministic refusal:** Dynamic unmaterialized PostgreSQL hybrid RRF (`halfvec(1536)` HNSW + length-normalized `ts_rank_cd(..., 1 | 32)`) -> pre-LLM bi-encoder gate -> `cohere/rerank-5-fast` -> post-rerank cross-encoder gate (`min_rerank_score=0.15`) -> dominant-doc `±1` adjacent-page expansion.
- **Fault-tolerant structured streaming:** Native `chat.completions` strict JSON Schema with incremental `"answer"` token streaming, runaway whitespace breaker, bounded self-healing retries with sampling perturbation, TTFT/chunk/total deadlines, circuit breaker, and fallback model hedging.
- **Multimodal PDFs at scale:** Ingest-time VLM extraction (tables + embedded text) rescues chart/cover pages before quarantine; query-time VLM reads up to 3 top-ranked 180 DPI visual pages strictly after the refusal gate.

## Architecture

```mermaid
flowchart LR
    PDF["PDF Corpus (Docling / PyMuPDF)"] --> VLM["Ingest-Time VLM (Charts & Text)"]
    VLM --> Gate["Inspect & MinHash LSH Dedup"]
    Gate -->|bad / dup| Q["doc_staging (QUARANTINED)"]
    Gate -->|clean| C["Table-Preserving Chunker"]
    C --> DB[("PostgreSQL 16 (halfvec HNSW + tsvector GIN)")]
    User["User Query (FastAPI SSE / Chainlit)"] --> Hyb["Hybrid RRF + Pre-LLM Gate"]
    DB --> Hyb
    Hyb -->|below floor| Refuse["Deterministic Refusal"]
    Hyb --> Rerank["Cohere Rerank + Post-Rerank Gate (0.15)"]
    Rerank -->|below floor| Refuse
    Rerank --> Adj["±1 Adjacent Pages + Query-Time VLM"]
    Adj --> LLM["Native SDK Stream + Self-Healing Retry"]
```

## Headline Benchmark Results

Full run history, failure taxonomy, and pixel-verified audit notes live in [docs/RAG_EXPERIMENT_LOG.md](docs/RAG_EXPERIMENT_LOG.md).

| Run | Corpus Scale | Profile | Page Recall@8 | Full-Page Recall@8 | Citation Grounding | Answer Correctness (Raw) | OOD Refusal | Failed Validations | p50 / p95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R5 | 24 finance PDFs (79 QAs) | `v1_naive` (dense-only) | 88.6% | 57.0% | 81.0% | 46.8% | 0.0% | 3 | 6.8s / 208.4s |
| R5 | 24 finance PDFs (79 QAs) | `v2_hybrid_table` | 82.3% | 46.8% | 72.2% | 46.8% | 0.0% | 6 | 6.1s / 22.8s |
| R5 | 24 finance PDFs (79 QAs) | `v3_hardened` (pre-rerank) | 92.4% | 62.0% | 89.9% | 64.6% | 100.0% | 0 | 7.2s / 19.9s |
| R16 | 8 domains, 192 PDFs (4,369 chunks) | `v3_hardened` (full stack) | 99.4% | 96.9% | 96.2% | 80.6% | 100.0% | 0 | 11.3s / 21.6s |
| R18 | 8 domains, 6,435 PDFs (95,468 chunks) | `v3_hardened` (`min_rerank=0.05`) | 96.9% | 91.9% | 93.8% | 76.2% | 70.0% | 2 | 11.8s / 42.6s |
| R19 | 8 domains, 6,435 PDFs (95,468 chunks) | `v3_hardened` (`min_rerank=0.15`) | **96.9%** | **91.9%** | **95.0%** | **78.1%** | **95.0%** | **0** | **10.9s / 22.7s** |

In R19 (`min_rerank_score=0.15` across all 95,468 chunks), **16/16 (100.0%) Cross-Domain Hard-OOD** queries were refused with **0 failed validations** and **95.0% `table_required` / 92.5% `text_only`** Raw Answer Correctness. The sole OOD leak (`ood_sourdough` in `commerce_manufacturing`) matched a real bread-recipe manual (`6241960`).

At 50k–95k chunks, `halfvec(1536)` HNSW halved index size (`391 MB -> 195 MB` at 50k), cutting filtered hybrid query latency from `51.24 ms -> 18.40 ms` (`-64.1%`) with `0.894 ms` HNSW `Index Scan` on `healthcare` (20,927 chunks).

## Documentation map

- [AGENTS.md](AGENTS.md) lists hard architectural boundaries and quick commands.
- [CONTEXT.md](CONTEXT.md) defines the domain glossary.
- [docs/adr/](docs/adr/) holds active architecture decision records.
- [docs/TESTING.md](docs/TESTING.md) describes unit tests, PostgreSQL integration tests, the live verification harness, and mechanical gates.
- [docs/DEPLOY_GCP.md](docs/DEPLOY_GCP.md) covers GCP Cloud Run and Cloud SQL bootstrap, database migration, and automated release deployments.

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

## Deploy to GCP (Cloud Run + Cloud SQL)

Automated deployment to Cloud Run, Cloud SQL for PostgreSQL 16, Artifact Registry, and Secret Manager runs in `.github/workflows/deploy.yml`. Complete the one-time GCP and GitHub Actions setup in [docs/DEPLOY_GCP.md](docs/DEPLOY_GCP.md), then push a `release/vX.Y` branch to run quality gates, build and push the container image, deploy to Cloud Run, and verify `/healthz`:

```bash
git checkout -b release/v0.1
git push -u origin release/v0.1
```

You can also trigger a manual redeploy of `main` or any `release/**` branch from **Actions > Deploy to GCP Cloud Run** (`workflow_dispatch`).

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

## Operational notes

- `cloudflare/wrangler.jsonc` sets `max_instances` to `1`, and `cloudflare/src/index.ts` routes all HTTP, SSE, and WebSocket requests to the `"primary"` container instance. Keeping one instance preserves in-memory `AccessGate` quota counters and login throttle state.
- `RagContainer` sets `sleepAfter = "15m"`. In server mode, `make_db_pool` sets `min_size=0`, `max_idle=240.0`, `check=AsyncConnectionPool.check_connection`, and `prepare_threshold=None`. Idle connections close before Neon's 5-minute auto-suspend, and stale TLS sockets are replaced on checkout.
- `PDF_SOURCE_DIR` and query-time visual page inspection are optional in container deployments. When `PDF_SOURCE_DIR` is unset, queries answer from indexed Markdown chunks and tables in PostgreSQL without local PDF files.
- CLI artifact outputs (`ingest --failures-output`, `eval --output`, `eval --cases-output`) are cleared during option parsing so a failed run does not leave an old file behind; `--help` and parse errors before the output option leave existing files intact.
