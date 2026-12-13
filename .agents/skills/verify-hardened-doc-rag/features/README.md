# Feature Map — `hardened-doc-rag` (Core + Postgres + Web/SSE)

Maintained index of verifiable user-facing and storage-boundary journeys.

| Feature | File | Mode | What it proves |
|---|---|---|---|
| Quarantine boundary & SQL FK | [quarantine-boundary.md](quarantine-boundary.md) | `quarantine-fk` | Bad pages route to `doc_staging` (`QUARANTINED`) and Postgres blocks raw SQL inserts into `document_chunks` (`SQLSTATE 23503`) |
| Hybrid retrieval & deterministic refusal | [hybrid-retrieval-and-refusal.md](hybrid-retrieval-and-refusal.md) | `hybrid-refusal` | Single-CTE dense+BM25 RRF answers in-domain table queries with citations and short-circuits OOD queries with 0 LLM calls |
| Idempotent & revised re-ingestion | [idempotent-reingest.md](idempotent-reingest.md) | `idempotent-reingest` | Identical re-ingest skips, revised bytes cascade + re-hydrate MinHash LSH, duplicate bytes under new `doc_id` quarantine cleanly |
| Web Auth, SSE & Rate Limiting | [web-auth-and-sse.md](web-auth-and-sse.md) | `web-sse` | FastAPI Magic Link HMAC cookie auth, header-spoof rejection, live Postgres SSE streaming, OOD refusal, and 429 rate-limit enforcement |
