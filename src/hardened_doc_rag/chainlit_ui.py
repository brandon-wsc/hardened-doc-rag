"""Chainlit UI shell mounted onto FastAPI via `mount_chainlit`.

Pure formatting helpers stay importable without Chainlit installed so unit tests can
verify starters, retrieval step traces, and citation card formatting offline.
"""

# Deliberately no `from __future__ import annotations`: Chainlit's `load_module` executes
# this file before registering it in `sys.modules`, and Python 3.12's dataclasses resolve
# stringified field annotations through `sys.modules[cls.__module__]`.
import importlib
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from hardened_doc_rag.access import AUTH_HEADER, QuotaRejected
from hardened_doc_rag.types import (
    AnswerDeltaEvent,
    AnsweredOutcome,
    CitedAnswer,
    DomainId,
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
    "ALL_DOMAINS_PROFILE",
    "SHOWCASE_STARTERS",
    "CitationCard",
    "DomainProfileSpec",
    "StarterSpec",
    "build_domain_profiles",
    "format_citation_cards",
    "format_domain_label",
    "format_retrieval_step",
    "resolve_header_session",
    "resolve_selected_domain",
]

_LOGGER = logging.getLogger(__name__)
ALL_DOMAINS_PROFILE = "all"
_DOMAIN_ACRONYMS = frozenset({"crm"})
_DOMAIN_SPLIT_RE = re.compile(r"[_-]+")


@dataclass(frozen=True, slots=True)
class DomainProfileSpec:
    name: str
    display_name: str
    markdown_description: str
    default: bool = False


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


def format_domain_label(domain: str) -> str:
    """Format a slugged domain identifier into a human-readable profile label."""
    parts = [part for part in _DOMAIN_SPLIT_RE.split(domain.strip()) if part]
    if not parts:
        return domain.strip()
    return " ".join(
        part.upper() if part.lower() in _DOMAIN_ACRONYMS else part.capitalize()
        for part in parts
    )


def build_domain_profiles(
    domains: Sequence[DomainId],
    *,
    default_domain: DomainId,
) -> list[DomainProfileSpec]:
    """Build Chainlit ChatProfile specs for indexed domains plus an All Domains option."""
    domain_names = sorted({str(d).strip() for d in domains if str(d).strip()})
    if not domain_names:
        domain_names = [str(default_domain)]
    default_name = str(default_domain) if str(default_domain) in domain_names else domain_names[0]

    profiles = [
        DomainProfileSpec(
            name=name,
            display_name=format_domain_label(name),
            markdown_description=f"Search indexed **{format_domain_label(name)}** documents.",
            default=(name == default_name),
        )
        for name in domain_names
    ]
    if len(domain_names) > 1:
        profiles.append(
            DomainProfileSpec(
                name=ALL_DOMAINS_PROFILE,
                display_name="All Domains",
                markdown_description=(
                    "Search across all indexed document domains without a domain filter."
                ),
                default=False,
            )
        )
    return profiles


def resolve_selected_domain(
    selected_profile: str | None,
    *,
    available_domains: Sequence[DomainId],
    default_domain: DomainId,
) -> DomainId | None:
    """Resolve a Chainlit chat_profile selection into a validated SearchFilter domain."""
    selected = selected_profile.strip() if selected_profile else ""
    available = tuple(dict.fromkeys(str(d).strip() for d in available_domains if str(d).strip()))
    if selected == ALL_DOMAINS_PROFILE:
        return None
    if selected and (not available or selected in available):
        return DomainId(selected)
    if not available or str(default_domain) in available:
        return default_domain
    return DomainId(available[0])


async def _load_available_domains(runtime: Any) -> tuple[DomainId, ...]:
    try:
        return tuple(await runtime.engine.list_domains())
    except Exception as exc:
        _LOGGER.warning("Failed to list indexed domains; falling back to default domain: %s", exc)
        return ()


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


async def _handle_user_message(cl: Any, message: Any) -> None:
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

    available_domains = await _load_available_domains(runtime)
    selected_profile = cl.user_session.get("chat_profile")
    active_domain = resolve_selected_domain(
        str(selected_profile) if selected_profile is not None else None,
        available_domains=available_domains,
        default_domain=runtime.default_domain,
    )
    req = QueryRequest(
        query=query_text,
        filters=SearchFilter(domain=active_domain),
    )
    reply = cl.Message(content="")
    await reply.send()

    try:
        async for event in runtime.engine.ask(req):
            await _handle_query_event(cl, reply, event)
    except Exception as exc:
        reply.content = f"Unexpected error while processing query: {exc}"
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

    @cl.set_chat_profiles
    async def set_chat_profiles(current_user: Any = None) -> list[Any]:
        _ = current_user
        runtime = get_active_runtime()
        available = await _load_available_domains(runtime)
        specs = build_domain_profiles(available, default_domain=runtime.default_domain)
        return [
            cl.ChatProfile(
                name=spec.name,
                display_name=spec.display_name,
                markdown_description=spec.markdown_description,
                default=spec.default,
            )
            for spec in specs
        ]

    @cl.set_starters
    async def set_starters() -> list[Any]:
        return [cl.Starter(label=s.label, message=s.message) for s in SHOWCASE_STARTERS]

    @cl.on_message
    async def on_message(message: Any) -> None:
        await _handle_user_message(cl, message)


_register_chainlit_handlers()
