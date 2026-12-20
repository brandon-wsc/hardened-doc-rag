# Feature: Quarantine Boundary & Storage FK

## Sub-features
- Empty page quarantine (`EMPTY_PAGE`)
- Garbled encoding quarantine (`CORRUPTED_ENCODING`)
- PostgreSQL composite foreign key (`fk_chunks_indexed_staging`) rejecting raw `document_chunks` inserts for `QUARANTINED` rows

## How to get to it (user POV)
Ingest a PDF containing blank or garbled pages via `Corpus.ingest()` under `v3_hardened`. Verify `doc_staging` records `QUARANTINED` with non-null `quarantine_reason` and `cleaned_markdown IS NULL`, and zero rows reach `document_chunks`.

## Driving it with verify_postgres.py
```bash
DATABASE_URL="postgresql://rag:rag_dev_password@localhost:55432/hardened_doc_rag" \
uv run --extra ui python .agents/skills/verify-hardened-doc-rag/scripts/verify_postgres.py \
  --mode quarantine-fk \
  --evidence-dir /tmp/verify-hardened-doc-rag-evidence/quarantine-fk
```
Expected end state: `passed: true`, `quarantined_pages: 2`, `raw_sql_fk_sqlstate: "23503"`.

## Gotchas
- `document_chunks.staging_status` is `GENERATED ALWAYS AS ('INDEXED') STORED`; do not include `staging_status` in `INSERT` column lists.
