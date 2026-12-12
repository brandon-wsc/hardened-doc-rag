# Feature: Idempotent & Revised Re-ingestion

## Sub-features
- Identical PDF re-ingest skips already-terminal pages (`skipped_idempotent=True`)
- Revised PDF bytes for an existing `doc_id` delete stale `doc_staging` rows (cascading chunks) and re-hydrate `MinHashLSH` so unchanged pages do not self-quarantine
- Identical PDF bytes uploaded under a different `doc_id` quarantine cleanly as `EXACT_DUPLICATE` without raising `UniqueViolation`

## How to get to it (user POV)
Call `Corpus.ingest()` repeatedly with the same PDF, a revised PDF under the same `doc_id`, and a duplicate PDF under a new `doc_id`.

## Driving it with verify_postgres.py
```bash
DATABASE_URL="postgresql://rag:rag_dev_password@localhost:55432/hardened_doc_rag" \
uv run python .agents/skills/verify-hardened-doc-rag/scripts/verify_postgres.py \
  --mode idempotent-reingest \
  --evidence-dir /tmp/verify-hardened-doc-rag-evidence/idempotent-reingest
```
Expected end state: `first_indexed: 1`, `second_skipped_idempotent: true`, `revised_indexed_without_self_quarantine: 1`, `new_doc_id_duplicate_quarantined: 1`.

## Gotchas
- Requires `Corpus.ensure_ready()` to have applied `sql/schema.sql` without the legacy `uq_staging_idempotency` constraint.
