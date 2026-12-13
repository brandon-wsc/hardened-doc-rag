---
name: verify-hardened-doc-rag
description: "Project-local self-harness for hardened-doc-rag (Core + Docker PostgreSQL 16 + FastAPI Web/SSE surface). Use when proving schema quarantine FK enforcement, idempotent ingestion/re-ingestion, single-CTE hybrid retrieval, deterministic refusal gating, and Magic Link SSE/rate-limit enforcement against a real Postgres container."
---

# Verify `hardened-doc-rag` (Core + Docker Postgres + Web/SSE)

Drives `hardened-doc-rag`'s core domain modules (`Corpus`, `QueryEngine`, `AccessGate`) and FastAPI HTTP/SSE layer (`web.py`) against a real **PostgreSQL 16 + `pgvector` + `tsvector`** instance started from [`docker-compose.yml`](../../../docker-compose.yml), using a deterministic local `ModelProvider` stub (zero live OpenRouter/OpenAI network calls).

## Launch

Start an isolated verification Postgres container (random host port or `POSTGRES_PORT=55432` so it never collides with a dev DB on `5432`):

```bash
COMPOSE_PROJECT_NAME=hardened-rag-verify \
POSTGRES_PORT=55432 \
docker compose up -d --wait postgres
```

Ready means `pg_isready` passes **and** `sql/schema.sql` has been applied (confirmed by Doctor below; `docker compose up -d --wait` waits for the healthcheck, and `Corpus.ensure_ready()` applies `sql/schema.sql` idempotently).

## Doctor

Read-only check confirming the verification Postgres container is reachable, `pgvector` is installed, and the schema tables exist:

```bash
DATABASE_URL="postgresql://rag:rag_dev_password@localhost:55432/hardened_doc_rag" \
uv run python .agents/skills/verify-hardened-doc-rag/scripts/verify_postgres.py --mode doctor
```

Expected exit code `0` and JSON line `"status": "ok"`.

## Drive

Run any single feature or the full core suite against the live container and write durable proof artifacts to an evidence directory **outside** the container volume:

```bash
EVIDENCE_DIR="/tmp/verify-hardened-doc-rag-evidence/$(date +%Y%m%d-%H%M%S)"
DATABASE_URL="postgresql://rag:rag_dev_password@localhost:55432/hardened_doc_rag" \
uv run python .agents/skills/verify-hardened-doc-rag/scripts/verify_postgres.py \
  --mode full \
  --evidence-dir "$EVIDENCE_DIR"
```

Supported `--mode` values:
- `doctor` — read-only connectivity + `pgvector` + schema check
- `quarantine-fk` — proves `doc_staging` quarantine + raw SQL `INSERT` into `document_chunks` for a `QUARANTINED` page fails with PostgreSQL `ForeignKeyViolation` (`fk_chunks_indexed_staging`)
- `hybrid-refusal` — proves real `Corpus.ingest` + single-CTE `_HYBRID_SQL` retrieval + in-domain `AnsweredOutcome` + out-of-domain `RefusedOutcome` (0 LLM calls)
- `idempotent-reingest` — proves identical re-ingest skips idempotently, revised bytes cascade old chunks and re-hydrate MinHash LSH without self-quarantining, and identical bytes under a new `doc_id` route to `EXACT_DUPLICATE`
- `web-sse` — proves FastAPI `MagicLinkAuthMiddleware` header-spoof rejection, Magic Link cookie exchange, live Postgres-backed `/api/query` SSE streaming (`answer` + `refused`), and 429 rate-limit enforcement
- `full` — runs all four feature proofs and writes `proof.json` + `summary.md` into `--evidence-dir`

## Evidence

Proof artifacts are written to `$EVIDENCE_DIR/proof.json` and `$EVIDENCE_DIR/summary.md`.
Proof standards:
- Real PostgreSQL 16 + `pgvector` container (`sql/schema.sql`), never SQLite or mocked cursors.
- Only `ModelProvider` (external OpenRouter/OpenAI HTTP boundary) is stubbed deterministically so proofs stay offline and reproducible.
- Capture both the action and DB side effects (`doc_staging` rows, `document_chunks` counts, exact Postgres SQLSTATE `23503` on FK rejection, retrieval scores, and `QueryEngine` outcomes).

## Cleanup

Tear down **only** the verification compose project and its anonymous/named volume — never touch the default dev stack and never delete `$EVIDENCE_DIR`:

```bash
COMPOSE_PROJECT_NAME=hardened-rag-verify docker compose down -v
```

Confirm evidence survives teardown:

```bash
ls -la "$EVIDENCE_DIR/proof.json" "$EVIDENCE_DIR/summary.md"
```

## Helpers

- [scripts/verify_postgres.py](scripts/verify_postgres.py) — executable Python harness driving `Corpus`, `QueryEngine`, `AccessGate`, and `web.py` against live PostgreSQL 16.
- [features/README.md](features/README.md) — maintained feature map for all verified journeys.
