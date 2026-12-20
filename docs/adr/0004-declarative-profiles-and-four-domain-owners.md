# ADR 0004: Four Deep Domain Owners and Declarative Evaluation Profiles

## Status

Active

## Context

Splitting ingestion and retrieval across loose procedural scripts (`01_fetch`, `02_parse`, `03_chunk`, `04_embed`) duplicates database logic, scatters invariants, and makes A/B benchmarking between Naive RAG and Hardened RAG error-prone.

## Decision

1. Organize core logic around four framework-free domain owners under `src/hardened_doc_rag/`:
   - `Corpus` (`corpus.py`): PDF extraction orchestration, deterministic quarantine rules, table-preserving Markdown chunking, MinHash LSH deduplication with lazy per-domain hydration, transactional Postgres staging/indexing, dynamic hybrid retrieval (`build_hybrid_retrieval_sql` with separate dense and lexical CTEs and a dense-only branch when the lexical query is empty, plus `build_dense_retrieval_sql` for dense-only profiles), deterministic refusal gating (`evaluate_refusal_gate`), optional post-refusal-gate second-stage reranking (only after `GroundedEvidence` passes the gate so OOD queries incur zero reranker calls), and optional post-rerank dominant-document `±1` adjacent page expansion within `SearchFilter` boundaries.
   - `QueryEngine` (`query_engine.py`): orchestrates `Corpus.retrieve(...)`, short-circuits `RefusedRetrieval` before generation, runs budgeted non-blocking (`asyncio.to_thread`) post-gate query-time visual page inspection (fail-open to text chunks), enforces `GenerationPolicy` TTFT/chunk/attempt/total deadlines, coordinates `ProviderCircuitRegistry` and optional fallback hedging, runs strict JSON Schema streaming, verifies citations, separates transport retries from bounded semantic healing retries with sampling perturbation, and converges all failures to typed `FailedOutcome` (`FailureKind`).
   - `AccessGate` (`access.py`): Magic Link HMAC token/cookie signing, per-session sliding-window rate limits, and global daily turn budget.
   - `ModelProvider`, `PageVisualDescriber`, `PageImageStore`, `QueryVisualReader`, & `ChunkReranker` (`providers.py`): narrow protocols isolating external OpenAI/OpenRouter embedding, structured streaming (with `GenerationOptions` and `FinishReason`/`ProviderError` boundary translation), ingest-time VLM chart/figure extraction, query-time PDF page rendering/visual reading, and `/rerank` calls.
2. Keep all four core modules plus `types.py` and `config.py` free of web/UI frameworks (`fastapi`, `starlette`, `chainlit`, `uvicorn`), enforced by `scripts/check-boundaries.py`.
3. Represent benchmark configurations declaratively via `PROFILES` (`v1_naive`, `v2_hybrid_table`, `v3_hardened`) in `types.py` (including `enable_vlm_captioning`, `enable_reranker`, `enable_query_visual_reading`, `enable_adjacent_page_expansion`, and `max_adjacent_chunks` for `v3_hardened`) so ingestion, retrieval, and evaluation share one source of truth.

## Consequences

- Unit and Postgres integration tests can drive the entire core without starting HTTP servers or calling external APIs.
- Adding or comparing RAG variants requires changing declarative `ProfileConfig` fields rather than forking pipelines.
- Contract changes to `src/hardened_doc_rag/types.py` require an accompanying ADR update (enforced by CI contract-drift gate).
