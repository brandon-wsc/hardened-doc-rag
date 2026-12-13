"""Native OpenAI-compatible ModelProvider adapter (works with OpenRouter and OpenAI).

Zero OpenAI SDK wire types escape this module.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from openai import AsyncOpenAI

from hardened_doc_rag.config import AppSettings
from hardened_doc_rag.types import (
    ChatMessage,
    EmbedPurpose,
    ModelCompletionDone,
    ModelStreamChunk,
    ModelTextDelta,
    Vector,
)

__all__ = ["OpenAIModelProvider", "make_provider"]


class OpenAIModelProvider:
    """Narrow ModelProvider backed by openai.AsyncOpenAI (OpenRouter or OpenAI)."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        llm_model: str,
        embedding_model: str,
        dimensions: int,
        embedding_api_key: str | None = None,
        embedding_base_url: str | None = None,
        embed_batch_size: int = 64,
        timeout_seconds: float = 60.0,
        max_tokens: int = 2048,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY must be set")
        self._llm_model = llm_model
        self._embedding_model = embedding_model
        self._dimensions = dimensions
        self._embed_batch_size = embed_batch_size
        self._max_tokens = max_tokens

        self._chat_client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
        )
        emb_key = embedding_api_key or api_key
        emb_url = embedding_base_url or base_url
        if emb_key == api_key and emb_url == base_url:
            self._embed_client = self._chat_client
        else:
            self._embed_client = AsyncOpenAI(
                api_key=emb_key,
                base_url=emb_url,
                timeout=timeout_seconds,
            )

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: Sequence[str], *, purpose: EmbedPurpose) -> list[Vector]:
        """Embed text batches via /embeddings (OpenRouter / OpenAI compatible)."""
        _ = purpose  # OpenAI-compatible embeddings endpoint does not separate task_type
        if not texts:
            return []

        vectors: list[Vector] = []
        for start in range(0, len(texts), self._embed_batch_size):
            batch = list(texts[start : start + self._embed_batch_size])
            resp = await self._embed_client.embeddings.create(
                model=self._embedding_model,
                input=batch,
                dimensions=self._dimensions,
            )
            ordered = sorted(resp.data, key=lambda item: item.index)
            for item in ordered:
                vec = tuple(float(x) for x in item.embedding)
                if len(vec) != self._dimensions:
                    raise ValueError(
                        f"Embedding model returned {len(vec)} dims, expected {self._dimensions}"
                    )
                vectors.append(vec)
        return vectors

    async def stream_structured(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any],
    ) -> AsyncIterator[ModelStreamChunk]:
        """Stream JSON constrained by json_schema via chat.completions (OpenRouter compatible)."""
        wire_messages: list[dict[str, str]] = [
            {"role": m.role, "content": m.content} for m in messages
        ]
        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {
                "name": "cited_answer",
                "strict": True,
                "schema": _ensure_strict_schema(json_schema),
            },
        }
        stream = await self._chat_client.chat.completions.create(
            model=self._llm_model,
            messages=wire_messages,  # type: ignore[arg-type]
            response_format=response_format,  # type: ignore[arg-type]
            temperature=0.0,
            max_tokens=self._max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )

        parts: list[str] = []
        input_tokens = 0
        output_tokens = 0

        async for chunk in stream:
            if chunk.usage is not None:
                input_tokens = int(chunk.usage.prompt_tokens or 0)
                output_tokens = int(chunk.usage.completion_tokens or 0)
            if not chunk.choices:
                continue
            delta_text = chunk.choices[0].delta.content
            if delta_text:
                parts.append(delta_text)
                yield ModelTextDelta(delta=delta_text)

        yield ModelCompletionDone(
            raw_json="".join(parts),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


def _ensure_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively enforce OpenAI/OpenRouter strict JSON Schema rules.

    Strict mode requires every object to set `additionalProperties: false` and list
    all property keys in `required` (including nullable fields).
    """
    out = dict(schema)
    if out.get("type") == "object":
        out["additionalProperties"] = False
        if "properties" in out and isinstance(out["properties"], dict):
            out["properties"] = {
                k: _ensure_strict_schema(v) if isinstance(v, dict) else v
                for k, v in out["properties"].items()
            }
            out["required"] = list(out["properties"].keys())
    if "items" in out and isinstance(out["items"], dict):
        out["items"] = _ensure_strict_schema(out["items"])
    if "$defs" in out and isinstance(out["$defs"], dict):
        out["$defs"] = {
            k: _ensure_strict_schema(v) if isinstance(v, dict) else v
            for k, v in out["$defs"].items()
        }
    return out


def make_provider(settings: AppSettings) -> OpenAIModelProvider:
    return OpenAIModelProvider(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        embedding_api_key=settings.resolved_embedding_api_key,
        embedding_base_url=settings.resolved_embedding_base_url,
    )
