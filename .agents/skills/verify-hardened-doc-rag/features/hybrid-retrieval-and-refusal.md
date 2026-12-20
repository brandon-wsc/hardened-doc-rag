# Feature: Hybrid Retrieval & Deterministic Refusal Gate

## Sub-features
- Table-preserving Markdown chunking (`has_table=True`) stored in `document_chunks` with `pgvector` HNSW + generated `tsvector` GIN
- Dynamic separate-CTE dense + lexical RRF retrieval returning exact `dense_similarity` and `bm25_score` (empty-lexical dense-only fallback is covered by unit and integration tests)
- Pre-LLM deterministic refusal gate short-circuiting out-of-domain queries before `ModelProvider.stream_structured`

## How to get to it (user POV)
Ask an in-domain table question and an out-of-domain question through `QueryEngine.ask(...).collect()`.

## Driving it with verify_postgres.py
```bash
DATABASE_URL="postgresql://rag:rag_dev_password@localhost:55432/hardened_doc_rag" \
uv run --extra ui python .agents/skills/verify-hardened-doc-rag/scripts/verify_postgres.py \
  --mode hybrid-refusal \
  --evidence-dir /tmp/verify-hardened-doc-rag-evidence/hybrid-refusal
```
Expected end state: `in_domain_outcome: "AnsweredOutcome"`, `ood_outcome: "RefusedOutcome"`, `llm_calls_on_ood: 0`.

## Gotchas
- Uses `_DeterministicProvider` so embeddings separate in-domain vs out-of-domain deterministically without live OpenRouter network calls.
