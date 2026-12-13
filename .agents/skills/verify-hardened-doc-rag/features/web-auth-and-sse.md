# Feature: Web Auth, SSE Streaming & Rate Limiting

- **Mode:** `--mode web-sse` (also included in `--mode full`)
- **Surface:** `web.py` (`create_app`, `MagicLinkAuthMiddleware`, `/healthz`, `/api/me`, `/api/query`) + `AccessGate` + live PostgreSQL 16 `Corpus` & `QueryEngine`
- **Hard Boundaries Verified:**
  - `AGENTS.md` #4: Deterministic pre-LLM refusal gate (`0` LLM calls on out-of-domain query)
  - ADR 0003: Magic Link HMAC cookie auth, client `X-Authenticated-User` stripping, and refused turns counting toward rate limits

## Flow Exercised

1. `GET /healthz` returns `200` without authentication.
2. `GET /api/me` with spoofed `X-Authenticated-User: spoofed_admin` and no cookie returns `401`.
3. `GET /api/me?token=<MAGIC_TOKEN>` returns `303` redirect to `/api/me` (token stripped) with `HttpOnly` signed `rag_demo_session` cookie.
4. `POST /api/query` (in-domain) streams SSE frames (`retrieval`, `delta`, `answer`) grounded in live Postgres `pgvector` + `tsvector` chunks.
5. `POST /api/query` (out-of-domain) streams `retrieval` + `refused` with `0` LLM calls and consumes a quota turn.
6. Third `POST /api/query` (with `per_session_limit=2`) returns `429 Too Many Requests` with `Retry-After` header.
