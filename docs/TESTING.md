# Testing Strategy — hardened-doc-rag

`hardened-doc-rag` uses three distinct verification layers so fast feedback stays under a second while database invariants and live surfaces are proven against real infrastructure.

## 1. Unit Tests (`pytest -m "not integration"`)

- **Scope**: Pure domain invariants, chunking/table preservation, quarantine rules, MinHash deduplication, `IncrementalJsonAnswerExtractor`, strict JSON schema hardening, refusal gating, self-healing retries, and `AccessGate` HMAC/rate-limit/budget logic.
- **Location**: `tests/test_*.py`
- **Dependencies**: None (no Docker, no network).
- **Command**:
  ```bash
  uv run pytest -v -m "not integration"
  ```

## 2. Postgres Integration Tests (`pytest -m integration`)

- **Scope**: Real PostgreSQL 16 + `pgvector` + `tsvector` invariants against `sql/schema.sql`:
  - Composite FK `fk_chunks_indexed_staging` rejecting raw SQL inserts for `QUARANTINED` staging rows (`SQLSTATE 23503`).
  - Single-CTE hybrid RRF retrieval + in-domain `AnsweredOutcome` + out-of-domain `RefusedOutcome` (`0` LLM calls).
  - Idempotent re-ingestion, revised-byte cascade without MinHash self-quarantine, and cross-`doc_id` `EXACT_DUPLICATE` routing.
- **Location**: `tests/integration/test_postgres_invariants.py`
- **Dependencies**: PostgreSQL 16 with `pgvector` (`DATABASE_URL` env var; CI provides a `pgvector/pgvector:pg16` service container). External LLM/PDF boundaries remain deterministically stubbed.
- **Command**:
  ```bash
  COMPOSE_PROJECT_NAME=hardened-rag-test POSTGRES_PORT=55432 docker compose up -d --wait postgres
  DATABASE_URL="postgresql://rag:rag_dev_password@localhost:55432/hardened_doc_rag" \
    uv run pytest -v --cov=hardened_doc_rag --cov-report=term-missing --cov-fail-under=80
  COMPOSE_PROJECT_NAME=hardened-rag-test docker compose down -v
  ```

## 3. Live-Surface Self-Harness (`.agents/skills/verify-hardened-doc-rag/`)

- **Scope**: Agent-drivable verification skill that launches an isolated container, runs `doctor`, drives live user-facing flows, and emits durable proof artifacts (`proof.json` + `summary.md`) outside container volumes.
- **Coverage**: Core quarantine/FK, hybrid retrieval + deterministic refusal, idempotent re-ingestion, FastAPI Magic Link HTTP/SSE/rate-limit, live CLI flow (`ingest` / `eval` / `serve`), and the mounted Chainlit UI over HTTP + Socket.IO. Requires `uv sync --frozen --extra ui`.

## Mechanical Gates

- `uv run ruff check .` — lint + complexity (`C901 <= 12`).
- `uv run basedpyright` — static typechecking (`standard` mode).
- `python3 scripts/check-boundaries.py` — enforces `AGENTS.md` Hard Boundary #1 (no LangChain/LlamaIndex) and keeps core modules free of web/UI imports.
- `scripts/test-pr-gate.sh` — verifies `pr-gate` hook payload matrix.
- CI `contract_drift` — requires a `docs/adr/` update whenever `sql/schema.sql` or `src/hardened_doc_rag/types.py` changes.
