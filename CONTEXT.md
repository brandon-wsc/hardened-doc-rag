# Domain Glossary — hardened-doc-rag

Terms only — no implementation details. Add or sharpen terms via domain modeling as the system evolves.

## Ingestion & Corpus

- **Document**: A source PDF identified by a stable `doc_id` and assigned to a business `domain` (e.g., `finance`).
- **Staging Page**: A single extracted page of a document tracked independently for idempotency, quality validation, and deduplication before indexing.
- **Quarantine**: The terminal isolation state (`QUARANTINED`) for a staging page that fails deterministic quality, corruption, or deduplication checks. Quarantined pages are recorded with a structured reason and are prohibited from entering the searchable chunk index.
- **Quarantine Reason**: The deterministic classification explaining why a page was isolated (e.g., empty text, garbled encoding, parse failure, exact duplicate, or near duplicate).
- **Table-Preserving Chunk**: A contiguous Markdown segment extracted from a clean page that never splits inside a Markdown table block, preserving row/column integrity for downstream retrieval and citation.
- **Idempotent Re-ingestion**: Re-submitting an unchanged document (matching content hash) skips already-terminal pages without re-indexing. Submitting revised bytes replaces prior staged pages and indexed chunks; an unavailable parser leaves prior indexed rows searchable.

## Retrieval & Guardrails

- **Retrieval Profile**: A named, declarative configuration controlling chunking, deduplication, retrieval mode, refusal gating, reranking, multimodal handling, and adjacent-page expansion for reproducible A/B evaluation (`v1_naive`, `v2_hybrid_table`, `v3_hardened`).
- **Hybrid Retrieval**: Combining semantic vector similarity with lexical full-text ranking via Reciprocal Rank Fusion (RRF) within strict metadata filter boundaries.
- **Lexical Rescue**: Allowing a high-confidence exact lexical match (such as a ticker, account code, or table label) to satisfy the refusal gate even when dense vector similarity alone falls below threshold.
- **Deterministic Refusal Gate**: A pre-generation decision boundary that short-circuits out-of-domain or low-evidence queries into a structured refusal without invoking the language model.

## Generation & Access

- **Cited Answer**: A validated response pairing answer text with explicit document, page, and verbatim quote citations grounded in the retrieved chunks.
- **Self-Healing Retry**: Bounded regeneration attempt(s) triggered when model output fails schema validation or cites a chunk/page absent from retrieved evidence.
- **Magic Link Session**: An authenticated demo session established through either a single-click signed link or a shared access password, bound to per-session rate limits and a global daily turn budget.
- **Turn Budget**: The bounded quota of query turns permitted per session window and globally per day; refused turns consume budget to bound embedding costs.
