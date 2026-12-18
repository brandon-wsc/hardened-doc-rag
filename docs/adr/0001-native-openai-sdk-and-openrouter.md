# ADR 0001: Native OpenAI-Compatible SDK with Strict JSON Schema Streaming

## Status

Active

## Context

`hardened-doc-rag` needs deterministic structured citations (`CitedAnswer`), low-latency token streaming, bounded self-healing retries on schema/citation failure, and zero black-box abstraction between application code and provider HTTP calls. Target inference runs against OpenRouter (or any OpenAI-compatible endpoint) configured via `OPENAI_BASE_URL`, with an optional separate embedding endpoint (`EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY`).

## Decision

1. Use the native `openai.AsyncOpenAI` SDK directly. Do not introduce LangChain, LlamaIndex, or PydanticAI (enforced mechanically by `scripts/check-boundaries.py`).
2. Call `chat.completions.create(..., response_format={"type": "json_schema", "json_schema": {"strict": True, ...}}, stream=True)` rather than the Responses API so OpenRouter and OpenAI-compatible proxies work without provider-specific adapters.
3. Recursively enforce `additionalProperties: false` and explicit `required` arrays across all object schemas (including nullable fields, `items`, and `$defs`) before sending schemas to the API.
4. Keep `answer` as the first field in `CitedAnswer` and stream partial `"answer"` text tokens incrementally via `IncrementalJsonAnswerExtractor`. Normalize/truncate `Citation.quote` at the 600-character Pydantic boundary. Pass `extra_body={"reasoning": {"effort": "none"}}` on the generator when `disable_reasoning_tokens=True` (omitted on `make_judge_provider` for non-reasoning judges) and emit zero-text heartbeats on reasoning deltas. Detect runaway whitespace degeneration early via `advance_whitespace_count`, separate transport retries (`max_transport_retries`) from semantic healing retries (`max_healing_retries=2` in `v3_hardened`, `0` in `v1_naive` and `v2_hybrid_table`), and perturb sampling parameters (`GenerationOptions`: `temperature`, `frequency_penalty`) on retries to break deterministic loops.
5. Pin embedding vector dimensionality to `VECTOR_DIMENSIONS = 1536` across schema and providers.

## Consequences

- Every request payload, retry, token count, and failure mode is inspectable and unit-testable without framework magic.
- Switching between OpenAI, OpenRouter, or self-hosted vLLM requires only environment variables (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `EMBEDDING_BASE_URL`).
- Any schema change to `CitedAnswer` must preserve `answer` as the first serialized field if incremental streaming UX is to remain immediate.
