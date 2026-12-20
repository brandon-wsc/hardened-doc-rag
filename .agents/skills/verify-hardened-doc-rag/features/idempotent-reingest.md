# Feature: Idempotent & Revised Re-ingestion

## Sub-features
- Identical PDF re-ingest skips already-terminal pages (`skipped_idempotent=True`)
- Revised PDF bytes for an existing `doc_id` re-index without self-quarantining
- Identical PDF bytes uploaded under a different `doc_id` quarantine cleanly without raising `UniqueViolation` (integration tests assert `EXACT_DUPLICATE`)

## How to get to it (user POV)
Call `Corpus.ingest()` repeatedly with the same PDF, a revised PDF under the same `doc_id`, and a duplicate PDF under a new `doc_id`.

## Driving it with verify_postgres.py
```bash
DATABASE_URL="postgresql://rag:rag_dev_password@localhost:55432/hardened_doc_rag" \
uv run --extra ui python .agents/skills/verify-hardened-doc-rag/scripts/verify_postgres.py \
  --mode idempotent-reingest \
  --evidence-dir /tmp/verify-hardened-doc-rag-evidence/idempotent-reingest
```
Expected end state: `first_indexed: 1`, `second_skipped_idempotent: true`, `revised_indexed_without_self_quarantine: 1`, `new_doc_id_duplicate_quarantined: 1`.

## Gotchas
- Requires `Corpus.ensure_ready()` to have applied `sql/schema.sql` without the legacy `uq_staging_idempotency` constraint.
- Dedup state hydrates lazily once per `(profile, domain)` from indexed `doc_staging` rows; resetting a document evicts only that document's entries. Unit tests in `tests/test_core_invariants.py` cover hydration and eviction; this mode does not assert chunk cascade counts.
- An unavailable parser preserves prior indexed rows; covered by unit tests in `tests/test_core_invariants.py`, not by this harness mode.
