"""Chainlit UI shell mounted onto FastAPI via `mount_chainlit`.

Pure formatting helpers stay importable without Chainlit installed so unit tests can
verify starters, retrieval step traces, and citation card formatting offline.
"""

# Deliberately no `from __future__ import annotations`: Chainlit's `load_module` executes
# this file before registering it in `sys.modules`, and Python 3.12's dataclasses resolve
# stringified field annotations through `sys.modules[cls.__module__]`.
import importlib
from dataclasses import dataclass
from typing import Any

from hardened_doc_rag.access import AUTH_HEADER, QuotaRejected
from hardened_doc_rag.types import (
    AnswerDeltaEvent,
    AnsweredOutcome,
    CitedAnswer,
    FailedOutcome,
    QueryRequest,
    RefusedOutcome,
    RetrievalCompletedEvent,
    RetrievalTrace,
    RetryResetEvent,
    SearchFilter,
    SessionId,
)
from hardened_doc_rag.web import get_active_runtime

__all__ = [
    "SHOWCASE_STARTERS",
    "CitationCard",
    "StarterSpec",
    "format_citation_cards",
    "format_retrieval_step",
    "resolve_header_session",
]


@dataclass(frozen=True, slots=True)
class StarterSpec:
    label: str
    message: str


@dataclass(frozen=True, slots=True)
class CitationCard:
    name: str
    content: str


SHOWCASE_STARTERS: tuple[StarterSpec, ...] = (
    StarterSpec(
        label="Table Extraction",
        message="What were the operating margins by segment in the FY2024 financial table?",
    ),
    StarterSpec(
        label="Out-of-Domain Refusal",
        message="How do I bake a crusty sourdough loaf at home?",
    ),
    StarterSpec(
        label="Cross-Page Citation",
        message="Summarize key revenue drivers and operating cash flows with page citations.",
    ),
)


def resolve_header_session(headers: dict[str, str]) -> str | None:
    """Read the middleware-verified X-Authenticated-User header case-insensitively."""
    for key, value in headers.items():
        if key.lower() == AUTH_HEADER and value.strip():
            return value.strip()
    return None


def format_retrieval_step(trace: RetrievalTrace) -> str:
    """Format retrieval scores and guardrail verdict for a collapsible Chainlit Step."""
    verdict = "PASS" if trace.gate_passed else f"REFUSED ({trace.refusal_reason.value if trace.refusal_reason else 'unknown'})"
    lines = [
        f"- **Guardrail Decision:** `{verdict}`",
        f"- **Max Dense Similarity:** `{trace.max_dense_similarity:.4f}`",
        f"- **Max BM25 Score:** `{trace.max_bm25_score:.4f}`",
        f"- **Top RRF Score:** `{trace.top_rrf_score:.4f}`",
        f"- **Chunks Inspected:** `{len(trace.chunks)}`",
    ]
    if trace.chunks:
        lines.append("")
        lines.append("**Top Candidates:**")
        for chunk in trace.chunks[:5]:
            table_tag = " `[table]`" if chunk.has_table else ""
            lines.append(
                f"- `{chunk.doc_id}` p.{chunk.page_number}{table_tag} "
                f"(dense `{chunk.dense_similarity:.3f}`, bm25 `{chunk.bm25_score:.3f}`, rrf `{chunk.rrf_score:.4f}`)"
            )
    return "\n".join(lines)


def format_citation_cards(answer: CitedAnswer) -> list[CitationCard]:
    """Build inline citation cards for each validated Citation in CitedAnswer."""
    cards: list[CitationCard] = []
    for idx, cite in enumerate(answer.citations, start=1):
        name = f"[{idx}] {cite.doc_id} p.{cite.page_number}"
        quoted = "\n> ".join(cite.quote.splitlines())
        content = f"**Source:** `{cite.doc_id}` — Page `{cite.page_number}`\n\n> {quoted}"
        cards.append(CitationCard(name=name, content=content))
    return cards


async def _handle_query_event(cl: Any, reply: Any, event: Any) -> None:
    if isinstance(event, RetrievalCompletedEvent):
        async with cl.Step(name="Retrieval & Guardrail", type="retrieval") as step:
            step.output = format_retrieval_step(event.trace)
    elif isinstance(event, AnswerDeltaEvent):
        await reply.stream_token(event.text_delta)
    elif isinstance(event, RetryResetEvent):
        reply.content = ""
        await reply.update()
    elif isinstance(event, AnsweredOutcome):
        cards = format_citation_cards(event.answer)
        reply.content = event.answer.answer
        reply.elements = [cl.Text(name=c.name, content=c.content, display="inline") for c in cards]
        await reply.update()
    elif isinstance(event, RefusedOutcome):
        reply.content = event.refusal_message
        await reply.update()
    elif isinstance(event, FailedOutcome):
        reply.content = f"Generation failed validation: {event.error_message}"
        await reply.update()


def _register_chainlit_handlers() -> None:
    try:
        cl: Any = importlib.import_module("chainlit")
    except ImportError:
        return

    @cl.header_auth_callback
    async def header_auth_callback(headers: dict[str, str]) -> Any:
        session_id = resolve_header_session(headers)
        if not session_id:
            return None
        return cl.User(identifier=session_id, metadata={"role": "demo_visitor"})

    @cl.data_layer
    def data_layer_callback() -> Any:
        # The RAG service owns the DATABASE_URL schema. Returning None stops Chainlit
        # from treating DATABASE_URL as a Chainlit data-layer database (which would
        # import asyncpg and run Chainlit's persistence migrations against our tables).
        return None

    @cl.set_starters
    async def set_starters() -> list[Any]:
        return [cl.Starter(label=s.label, message=s.message) for s in SHOWCASE_STARTERS]

    @cl.on_message
    async def on_message(message: Any) -> None:
        runtime = get_active_runtime()
        user = cl.user_session.get("user")
        if user is None or not str(getattr(user, "identifier", "")).strip():
            await cl.Message(content="Authentication required. Open via your Magic Link.").send()
            return
        query_text = str(message.content).strip()
        if not query_text:
            await cl.Message(content="Please enter a non-empty question.").send()
            return

        session_id = SessionId(str(user.identifier))
        permit = runtime.gate.authorize_turn(session_id)
        if isinstance(permit, QuotaRejected):
            await cl.Message(content=f"Rate limit reached: {permit.message}").send()
            return

        req = QueryRequest(
            query=query_text,
            filters=SearchFilter(domain=runtime.default_domain),
        )
        reply = cl.Message(content="")
        await reply.send()

        try:
            async for event in runtime.engine.ask(req):
                await _handle_query_event(cl, reply, event)
        except Exception as exc:
            reply.content = f"Unexpected error while processing query: {exc}"
            await reply.update()


_register_chainlit_handlers()
