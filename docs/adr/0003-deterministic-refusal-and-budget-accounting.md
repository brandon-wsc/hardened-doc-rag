# ADR 0003: Deterministic Pre-LLM Refusal Gate and Refused-Turn Budget Accounting

## Status

Active

## Context

Out-of-domain or unsupported queries are the primary source of RAG hallucinations and wasted LLM spend. In addition, a public interview demo behind a Magic Link still exposes embedding API costs if a client sends repeated out-of-domain queries.

## Decision

1. Evaluate retrieval evidence deterministically before invoking the generation model (`Corpus.evaluate_refusal_gate` / `Corpus.evaluate_post_rerank_gate` / `QueryEngine`):
   - A query passes the first-stage gate when `max_dense_similarity >= thresholds.min_dense_similarity` (`0.38`) OR when lexical rescue triggers (`max_bm25_score >= thresholds.lexical_rescue_min_bm25` (`0.28`) AND `max_dense_similarity >= thresholds.lexical_rescue_dense_floor` (`0.22`)).
   - When cross-encoder reranking returns scores under `enforce_refusal_gate=True`, a second-stage deterministic post-rerank gate requires `max_rerank_score >= thresholds.min_rerank_score` (`0.05`); queries below this floor short-circuit with `RefusalReason.LOW_RERANK_SCORE` before adjacent-page expansion, query-time VLM reading, and LLM generation.
   - Queries below threshold short-circuit immediately with `RefusedOutcome` and `0` LLM generation calls.
2. Count refused turns against the per-session sliding window (15 req / 10 min) and global daily cap (150 req / day) in `AccessGate.authorize_turn`.
3. Enforce Magic Link authentication (`?token=<MAGIC_TOKEN>` -> `HttpOnly` HMAC-signed `rag_demo_session` cookie) at the FastAPI middleware layer, stripping any client-supplied `X-Authenticated-User` header before injecting the verified identity for Chainlit.

## Consequences

- Hallucinations on out-of-domain queries are prevented structurally before generation, with zero generation latency and zero generation token cost.
- Repeated out-of-domain probing cannot bypass rate limits to drain embedding API quota.
- Gate enforcement is toggled per profile (`ProfileConfig.enforce_refusal_gate`) with shared numeric bounds in `RelevanceThresholds`, enabling controlled A/B measurement between `v1_naive` (no refusal gate) and `v3_hardened`.
