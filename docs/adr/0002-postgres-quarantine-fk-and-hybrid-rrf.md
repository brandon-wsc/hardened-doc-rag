# ADR 0002: Single PostgreSQL 16 Store with Composite Quarantine FK and Hybrid RRF

## Status

Active

## Context

Ingestion must guarantee that corrupted, empty, unparseable, or duplicate PDF pages never pollute the searchable vector index, even if application code has a bug. At the same time, retrieval must combine semantic recall (`pgvector`) with exact financial/table term matching (`tsvector`) inside a single low-latency store that runs identically in local Docker and managed cloud Postgres.

## Decision

1. Use a single PostgreSQL 16 database with `pgvector` (`halfvec(1536)` expression HNSW cosine index over the full-precision `vector(1536)` column, halving index memory/disk footprint while retaining exact 32-bit `dense_similarity` rescoring on retrieved candidates) and native `tsvector` (GIN index) for both staging and indexed chunks (`sql/schema.sql`).
2. Enforce the quarantine boundary at the database schema level:
   - `doc_staging` tracks every `(profile, domain, doc_id, page_number)` with SHA-256 content hashes, status (`PENDING`, `CLEANED`, `QUARANTINED`, `INDEXED`), and `quarantine_reason`. Exact (`idx_staging_exact_dedup`) and near-duplicate (in-memory MinHash LSH) deduplication are scoped to `(profile, domain)` so shared PDFs across distinct domains ingest and query independently while duplicates within a domain still quarantine cleanly.
   - `document_chunks` carries a generated column `staging_status TEXT NOT NULL GENERATED ALWAYS AS ('INDEXED') STORED` and composite foreign key `fk_chunks_indexed_staging` referencing `doc_staging(staging_id, status) ON DELETE CASCADE`.
   - Any attempt to insert a chunk for a `QUARANTINED` (or non-`INDEXED`) staging row fails with PostgreSQL `SQLSTATE 23503` (`ForeignKeyViolation`).
3. Do not place a global `UNIQUE (profile, file_sha256, page_number)` constraint on `doc_staging`; identical bytes uploaded under a new `doc_id` must route cleanly to `QUARANTINED` with reason `EXACT_DUPLICATE` instead of raising `UniqueViolation`.
4. Execute hybrid retrieval (dense `halfvec(1536)` cosine HNSW search with `SET LOCAL hnsw.iterative_scan = relaxed_order` + OR-joined `to_tsquery('english', ...)` with length-normalized `ts_rank_cd(..., 1 | 32)` + Reciprocal Rank Fusion) in a single SQL statement with separate unmaterialized `dense` and `lexical` CTEs and dynamically omitted optional `WHERE` predicates (`profile`, optional `domain`, `doc_id`, `has_table`) so the planner uses the HNSW and GIN indexes rather than materializing a shared filter CTE. Final candidates are rescored with exact `vector(1536)` cosine similarity before the refusal gate.
5. Use local Docker (`pgvector/pgvector:pg16`) for development/CI and Neon for production deployment (scale-to-zero without 7-day auto-pause) using standard SQL with no vendor lock-in.

## Consequences

- Quarantine is a structural database invariant rather than an application convention.
- Re-ingesting a revised document deletes its prior `doc_staging` rows, automatically cascading old chunks, and re-hydrates in-memory MinHash LSH state (`scheme="affine64"`) so revised pages never self-quarantine.
- Schema changes in `sql/schema.sql` require an accompanying ADR update (enforced by CI contract-drift gate).
