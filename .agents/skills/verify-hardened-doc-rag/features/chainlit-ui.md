# Feature: Chainlit UI Live Flow (`/chat`)

## Sub-features
- Chainlit mounted onto FastAPI at `/chat`, gated by the same `rag_demo_session` Magic Link cookie middleware (anonymous `/chat` and `/api/me` return `401`)
- Header-based login: `POST /chat/auth/header` uses the middleware-injected `x-authenticated-user` header (Chainlit's `header_auth_callback`) and sets the `access_token` JWT cookie
- Starter prompts exposed at `/chat/project/settings`: `Table Extraction`, `Out-of-Domain Refusal`, `Cross-Page Citation`
- Socket.IO chat at `/chat/ws/socket.io`: `client_message` → `Retrieval & Guardrail` step + streamed tokens (`stream_start`/`stream_token`) + final answer `update_message`
- Inline citation cards: `AnsweredOutcome` attaches `cl.Text` elements (`element` event, e.g. `[1] verify_10k p.1`, `type: "text"`, `display: "inline"`), persisted and fetched from `/chat/project/file/{chainlitKey}?session_id=<sid>`
- Out-of-domain query returns the deterministic refusal message with 0 generator calls
- Third message in the same session (with `PER_SESSION_LIMIT=2`) returns `Rate limit reached: …` with 0 generator calls

## How to get to it (user POV)
Open the app root (`/` redirects to `/chat`), which requires a Magic Link session: visiting `/api/me?token=<MAGIC_TOKEN>` sets `rag_demo_session` and redirects. The Chainlit SPA then exchanges the authenticated header at `/chat/auth/header`, connects its Socket.IO client to `/chat/ws/socket.io` with both cookies, and the user sends chat messages (or clicks a starter). They see a collapsible Retrieval & Guardrail step, streaming answer tokens, and inline citation cards; an OOD question gets the refusal message; exceeding the per-session quota shows Rate limit reached.

## Driving it with verify_postgres.py
```bash
DATABASE_URL="postgresql://rag:rag_dev_password@localhost:55432/hardened_doc_rag" \
uv run --extra ui python .agents/skills/verify-hardened-doc-rag/scripts/verify_postgres.py \
  --mode chainlit-ui \
  --evidence-dir /tmp/verify-hardened-doc-rag-evidence/chainlit-ui
```
Expected end state: `passed: true`, `chat_shell_status: 200`, `chainlit_require_login: true`, `chainlit_header_auth: true`, `starter_labels: ["Table Extraction", "Out-of-Domain Refusal", "Cross-Page Citation"]`, `socket_connected: true`, `stream_events_for_answer` non-empty, `citation_element.content_http_status: 200`, `citation_element.content_contains_quote: true`, `llm_calls_on_ood: 0`, final `rate_limit_message` starting `Rate limit reached:`.

## Gotchas
- **Do not add `from __future__ import annotations` to `src/hardened_doc_rag/chainlit_ui.py`**: Chainlit's `load_module` executes the file before inserting it into `sys.modules`, and Python 3.12.13's `dataclasses` resolves string annotations via `sys.modules[cls.__module__]`, crashing `@dataclass` at server startup.
- **Chainlit treats `DATABASE_URL` as its own data-layer database** (imports `asyncpg` and its schema). `chainlit_ui.py` registers `@cl.data_layer` returning `None` so our RAG database is never used for Chainlit persistence; keep that callback.
- Requires the optional `ui` extra (`chainlit`, `python-socketio`): `uv sync --frozen --extra ui` and always invoke with `uv run --extra ui` so `uv` does not prune it. The `ui` extra pins `traceloop-sdk>=0.64.1` (0.64.0 fails to import against the locked `opentelemetry-sdk`).
- `CHAINLIT_APP_ROOT` must point at an existing directory; the harness creates a temp scratch root so Chainlit's `.chainlit/` config/translations never litter the repo. `CHAINLIT_AUTH_SECRET` is required whenever login is required.
- HTTP ordering matters: `/chat` redirects `307` to `/chat/`; `/chat/project/settings` and other user routes need the `access_token` JWT cookie from `POST /chat/auth/header` **after** the `rag_demo_session` cookie. The Socket.IO handshake needs **both** cookies (`rag_demo_session` + `access_token`) or the FastAPI middleware rejects the websocket before Chainlit auth runs.
- Chainlit's `header_auth_callback` receives `request.headers`, which contains `x-authenticated-user` injected by `MagicLinkAuthMiddleware`; `resolve_header_session` reads it case-insensitively.
- The fixture `verify_10k` (finance table with `Cloud | 31.4%`) is seeded by the harness; the answer text must match `Cloud segment operating margin was 31.4% in FY2024.` from the stub generator.
