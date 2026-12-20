# Agent brief — hardened-doc-rag

Short map for coding agents. Prefer these sources over inventing parallel docs or shapes. Do not copy these rules into `.cursor/rules` or `CLAUDE.md`.

## What this is

Production-grade, fault-tolerant PDF RAG system evaluated against `Salesforce/UniDoc-Bench` (starting with the `finance` subset). Built with Python 3.11-3.13 (`uv`), FastAPI + Pydantic v2, PostgreSQL (`pgvector` + `tsvector`), native LLM SDKs, and Chainlit mounted on FastAPI.

## Single sources of truth

| Concern | Authority | Notes |
|---------|-----------|-------|
| Domain glossary | [`CONTEXT.md`](CONTEXT.md) | Terms only — no implementation |
| Active decisions (ADR) | [`docs/adr/`](docs/adr/) | Active decisions only (git keeps history); ADR changes (create/rewrite/delete) require human approval |
| Testing layers | [`docs/TESTING.md`](docs/TESTING.md) | Unit vs Postgres integration vs live-surface self-harness |

## Hard boundaries

1. **No black-box RAG frameworks** — use native LLM SDKs with Structured Outputs + Pydantic v2 validation directly (no LangChain / LlamaIndex / PydanticAI).
2. **Quarantine before indexing** — corrupted or unparseable pages route to `doc_staging` with status `QUARANTINED` and a reason; they must never enter `document_chunks`.
3. **Table-preserving chunking** — never split chunks inside a Markdown table.
4. **Deterministic refusal gate** — queries below the relevance score threshold short-circuit before LLM generation.
5. **Scoped corpus SQL**: Application SQL touching `doc_staging` or `document_chunks` filters by `profile`, and by `domain` on writes and domain-targeted reads. Exceptions are exact `staging_id` chunk cleanup, optional domain filters, `_build_filter_where`-generated `where_sql` (profile-scoped, optional domain for corpus-wide retrieval), and the profile-scoped `list_domains` catalog. Enforced by `scripts/check-boundaries.py`.

## Branching & PRs

- Integration branch: `main` (on-demand `release/vX.Y`; hotfixes cherry-picked back to `main`).
- Squash merge PRs; ASCII-only Conventional Commit PR titles (`type(scope): summary`, <=72 chars).
- Run `/bstack-open-pr` (includes `/bstack-code-review`, which writes a v2 diff-bound receipt via `pr-gate-stamp.sh <base>`). Never auto-merge.

## Quick commands

```bash
# Install / sync dependencies
uv sync --frozen

# Lint, typecheck, boundary check, and unit tests
uv run ruff check .
uv run basedpyright
python3 scripts/check-boundaries.py
uv run pytest -v -m "not integration"

# Verify pr-gate payload matrix
scripts/test-pr-gate.sh
```
