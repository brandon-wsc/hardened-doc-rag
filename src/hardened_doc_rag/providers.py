"""Native OpenAI-compatible ModelProvider adapter (works with OpenRouter and OpenAI).

Zero OpenAI SDK or httpx wire types escape this module.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import math
import os
import pathlib
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any
from uuid import uuid4

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from hardened_doc_rag.config import AppSettings
from hardened_doc_rag.types import (
    ChatMessage,
    EmbedPurpose,
    FinishReason,
    GenerationOptions,
    ModelCompletionDone,
    ModelStreamChunk,
    ModelTextDelta,
    ProviderError,
    ProviderErrorKind,
    RerankResult,
    Vector,
    advance_whitespace_count,
)

__all__ = [
    "DirectoryPdfPageImageStore",
    "OpenAIModelProvider",
    "OpenAIQueryVisualReader",
    "OpenAIVisionDescriber",
    "OpenRouterReranker",
    "make_fallback_providers",
    "make_judge_provider",
    "make_page_image_store",
    "make_provider",
    "make_query_visual_reader",
    "make_reranker",
    "make_visual_describer",
]

_SAFE_DOC_ID_RE = re.compile(r"[^A-Za-z0-9._-]")

_QUERY_VLM_SYSTEM_PROMPT = (
    "You are a precision financial and technical visual analyst inspecting original PDF page "
    "images to answer a user's question directly from the pixels. "
    "Examine all relevant charts, graphs, plots, tables, and diagrams on the attached page(s) "
    "and report exact chart values, axis labels, units, legends, curve trajectories "
    "(peaks, troughs, turning points, years/quarters), visual volatility comparisons, and "
    "diagram hierarchies needed to answer the question. "
    "Cite (doc_id, page_number) for every observation. "
    "Read directly from the pixels and never guess or invent values that are not clearly visible."
)

_VLM_SYSTEM_PROMPT = (
    "You extract visual data from PDF pages for a multi-domain RAG index. "
    "Extract all charts, graphs, plots, diagrams, infographics, embedded visual tables, "
    "and any readable text embedded inside images (such as journal covers, ISSN/edition metadata, "
    "posters, flyers, schedules, signs, forms, or screenshots) as concise, structured Markdown. "
    "Format numeric series (bar, line, grouped, or pie charts) as Markdown pipe tables with clear "
    "headers, figure/chart titles, axis labels/units, legend entries, exact data point values or "
    "percentages, and key callouts. "
    "Do not transcribe ordinary body paragraphs already in the page text. "
    "Reply with exactly NO_VISUAL_DATA only if the page contains solely purely decorative logos, "
    "borders, headers, footers, blank space, or text-free photographs with no informational chart, "
    "figure, or readable image text."
)


def _has_reasoning_heartbeat(delta_obj: object) -> bool:
    return bool(
        getattr(delta_obj, "reasoning", None) or getattr(delta_obj, "reasoning_content", None)
    )


def _map_finish_reason(raw: str | None) -> FinishReason:
    if raw is None:
        return FinishReason.STOP
    mapping = {
        "stop": FinishReason.STOP,
        "length": FinishReason.LENGTH,
        "content_filter": FinishReason.CONTENT_FILTER,
        "tool_calls": FinishReason.TOOL_CALLS,
    }
    return mapping.get(raw.strip().lower(), FinishReason.UNKNOWN)


def _translate_provider_error(exc: Exception, *, model_id: str) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, RateLimitError):
        return ProviderError(
            str(exc),
            kind=ProviderErrorKind.RATE_LIMITED,
            retryable=True,
            status_code=getattr(exc, "status_code", 429),
            provider_model=model_id,
        )
    if isinstance(exc, (APITimeoutError, httpx.TimeoutException)):
        return ProviderError(
            str(exc),
            kind=ProviderErrorKind.TIMEOUT,
            retryable=True,
            provider_model=model_id,
        )
    if isinstance(exc, (APIConnectionError, httpx.TransportError)):
        return ProviderError(
            str(exc),
            kind=ProviderErrorKind.CONNECTION,
            retryable=True,
            provider_model=model_id,
        )
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        if status == 429:
            return ProviderError(
                str(exc),
                kind=ProviderErrorKind.RATE_LIMITED,
                retryable=True,
                status_code=status,
                provider_model=model_id,
            )
        if status == 408:
            return ProviderError(
                str(exc),
                kind=ProviderErrorKind.TIMEOUT,
                retryable=True,
                status_code=status,
                provider_model=model_id,
            )
        if status is not None and status >= 500:
            return ProviderError(
                str(exc),
                kind=ProviderErrorKind.SERVER_ERROR,
                retryable=True,
                status_code=status,
                provider_model=model_id,
            )
        return ProviderError(
            str(exc),
            kind=ProviderErrorKind.CLIENT_REJECTED,
            retryable=False,
            status_code=status,
            provider_model=model_id,
        )
    return ProviderError(
        str(exc),
        kind=ProviderErrorKind.UNKNOWN,
        retryable=False,
        provider_model=model_id,
    )


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    return min(60.0, seconds)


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
        embed_concurrency: int = 4,
        embed_max_retries: int = 5,
        embed_retry_base_seconds: float = 1.0,
        timeout_seconds: float = 60.0,
        max_tokens: int = 8192,
        disable_reasoning: bool = False,
        max_consecutive_whitespace: int = 256,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY must be set")
        if max_consecutive_whitespace < 16:
            raise ValueError("max_consecutive_whitespace must be >= 16")
        self._llm_model = llm_model
        self._embedding_model = embedding_model
        self._dimensions = dimensions
        self._embed_batch_size = max(1, embed_batch_size)
        self._embed_concurrency = max(1, embed_concurrency)
        self._embed_max_retries = max(0, embed_max_retries)
        self._embed_retry_base_seconds = embed_retry_base_seconds
        self._max_tokens = max_tokens
        self._disable_reasoning = disable_reasoning
        self._max_consecutive_whitespace = max_consecutive_whitespace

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

    @property
    def llm_model(self) -> str:
        return self._llm_model

    @property
    def model_id(self) -> str:
        return self._llm_model

    def with_model(self, llm_model: str) -> OpenAIModelProvider:
        """Return a sibling adapter sharing HTTP clients for a fallback model."""
        if not llm_model:
            raise ValueError("llm_model must be non-empty")
        sibling = type(self).__new__(type(self))
        sibling._llm_model = llm_model
        sibling._embedding_model = self._embedding_model
        sibling._dimensions = self._dimensions
        sibling._embed_batch_size = self._embed_batch_size
        sibling._embed_concurrency = self._embed_concurrency
        sibling._embed_max_retries = self._embed_max_retries
        sibling._embed_retry_base_seconds = self._embed_retry_base_seconds
        sibling._max_tokens = self._max_tokens
        sibling._disable_reasoning = self._disable_reasoning
        sibling._max_consecutive_whitespace = self._max_consecutive_whitespace
        sibling._chat_client = self._chat_client
        sibling._embed_client = self._embed_client
        return sibling

    async def _embed_batch_with_retry(self, batch: list[str]) -> list[Vector]:
        resp: Any = None
        for attempt in range(self._embed_max_retries + 1):
            try:
                resp = await self._embed_client.embeddings.create(
                    model=self._embedding_model,
                    input=batch,
                    dimensions=self._dimensions,
                )
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                translated = _translate_provider_error(exc, model_id=self._embedding_model)
                if not translated.retryable or attempt >= self._embed_max_retries:
                    raise translated from exc
                retry_after = _extract_retry_after_seconds(exc)
                delay = (
                    retry_after
                    if retry_after is not None
                    else min(60.0, self._embed_retry_base_seconds * (2**attempt))
                )
                await asyncio.sleep(delay)

        ordered = sorted(resp.data, key=lambda item: item.index)
        vectors: list[Vector] = []
        for item in ordered:
            vec = tuple(float(x) for x in item.embedding)
            if len(vec) != self._dimensions:
                raise ValueError(
                    f"Embedding model returned {len(vec)} dims, expected {self._dimensions}"
                )
            vectors.append(vec)
        return vectors

    async def embed(self, texts: Sequence[str], *, purpose: EmbedPurpose) -> list[Vector]:
        """Embed text batches via /embeddings (OpenRouter / OpenAI compatible)."""
        _ = purpose  # OpenAI-compatible embeddings endpoint does not separate task_type
        if not texts:
            return []

        batches = [
            list(texts[start : start + self._embed_batch_size])
            for start in range(0, len(texts), self._embed_batch_size)
        ]
        if len(batches) <= 1 or self._embed_concurrency <= 1:
            vectors: list[Vector] = []
            for batch in batches:
                vectors.extend(await self._embed_batch_with_retry(batch))
            return vectors

        sem = asyncio.Semaphore(self._embed_concurrency)

        async def _run_batch(batch: list[str]) -> list[Vector]:
            async with sem:
                return await self._embed_batch_with_retry(batch)

        batch_results = await asyncio.gather(*(_run_batch(batch) for batch in batches))
        return [vec for batch_vecs in batch_results for vec in batch_vecs]

    def _build_stream_kwargs(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any],
        options: GenerationOptions | None,
    ) -> dict[str, Any]:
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
        kwargs: dict[str, Any] = {
            "model": self._llm_model,
            "messages": wire_messages,
            "response_format": response_format,
            "temperature": options.temperature if options is not None else 0.0,
            "max_tokens": self._max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if options is not None and options.frequency_penalty != 0.0:
            kwargs["frequency_penalty"] = options.frequency_penalty
        if self._disable_reasoning:
            kwargs["extra_body"] = {"reasoning": {"effort": "none"}}
        return kwargs

    async def stream_structured(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any],
        options: GenerationOptions | None = None,
    ) -> AsyncIterator[ModelStreamChunk]:
        """Stream JSON constrained by json_schema via chat.completions (OpenRouter compatible)."""
        kwargs = self._build_stream_kwargs(messages, json_schema=json_schema, options=options)

        parts: list[str] = []
        input_tokens = 0
        output_tokens = 0
        consecutive_whitespace = 0
        finish_reason = FinishReason.STOP
        stream: Any = None

        try:
            stream = await self._chat_client.chat.completions.create(**kwargs)
            async for chunk in stream:
                if chunk.usage is not None:
                    input_tokens = int(chunk.usage.prompt_tokens or 0)
                    output_tokens = int(chunk.usage.completion_tokens or 0)
                if not chunk.choices:
                    continue
                raw_finish = chunk.choices[0].finish_reason
                if raw_finish is not None:
                    finish_reason = _map_finish_reason(raw_finish)
                delta_obj = chunk.choices[0].delta
                delta_text = delta_obj.content
                if delta_text:
                    consecutive_whitespace = advance_whitespace_count(
                        delta_text,
                        consecutive_whitespace,
                        limit=self._max_consecutive_whitespace,
                        model_id=self._llm_model,
                    )
                    parts.append(delta_text)
                    yield ModelTextDelta(delta=delta_text)
                elif _has_reasoning_heartbeat(delta_obj):
                    yield ModelTextDelta(delta="")
        except asyncio.CancelledError:
            raise
        except ProviderError:
            raise
        except Exception as exc:
            raise _translate_provider_error(exc, model_id=self._llm_model) from exc
        finally:
            if stream is not None:
                with contextlib.suppress(Exception):
                    await stream.close()

        yield ModelCompletionDone(
            raw_json="".join(parts),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason=finish_reason,
        )


_UNSUPPORTED_STRICT_SCHEMA_KEYWORDS = frozenset(
    {
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minItems",
        "maxItems",
        "pattern",
        "format",
    }
)


def _ensure_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively enforce OpenAI/OpenRouter/Cohere strict JSON Schema rules.

    Strict mode requires every object to set `additionalProperties: false` and list
    all property keys in `required` (including nullable fields), and several strict
    grammar backends (e.g., Cohere) reject validation-only keywords like `minLength`
    or numeric bounds (which Pydantic v2 enforces post-parse anyway).
    """
    out = {k: v for k, v in schema.items() if k not in _UNSUPPORTED_STRICT_SCHEMA_KEYWORDS}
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
    for union_key in ("anyOf", "oneOf", "allOf"):
        if union_key in out and isinstance(out[union_key], list):
            out[union_key] = [
                _ensure_strict_schema(item) if isinstance(item, dict) else item
                for item in out[union_key]
            ]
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
        embed_batch_size=settings.embed_batch_size,
        embed_concurrency=settings.embed_concurrency,
        timeout_seconds=settings.llm_timeout_seconds,
        max_tokens=settings.llm_max_tokens,
        disable_reasoning=settings.disable_reasoning_tokens,
        max_consecutive_whitespace=settings.gen_max_consecutive_whitespace,
    )


def make_fallback_providers(
    settings: AppSettings,
    *,
    share_from: OpenAIModelProvider | None = None,
) -> tuple[OpenAIModelProvider, ...]:
    models = settings.resolved_fallback_llm_models
    if not models:
        return ()
    base = share_from if share_from is not None else make_provider(settings)
    return tuple(base.with_model(model) for model in models)


def make_judge_provider(settings: AppSettings) -> OpenAIModelProvider:
    return OpenAIModelProvider(
        api_key=settings.resolved_judge_api_key,
        base_url=settings.resolved_judge_base_url,
        llm_model=settings.resolved_judge_model,
        embedding_model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        embedding_api_key=settings.resolved_embedding_api_key,
        embedding_base_url=settings.resolved_embedding_base_url,
        embed_batch_size=settings.embed_batch_size,
        embed_concurrency=settings.embed_concurrency,
        timeout_seconds=settings.llm_timeout_seconds,
        max_tokens=settings.llm_max_tokens,
        disable_reasoning=False,
        max_consecutive_whitespace=settings.gen_max_consecutive_whitespace,
    )


class OpenAIVisionDescriber:
    """Narrow PageVisualDescriber backed by openai.AsyncOpenAI multimodal chat completions."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        vlm_model: str,
        timeout_seconds: float = 60.0,
        max_tokens: int = 2048,
        max_retries: int = 4,
        retry_base_seconds: float = 2.0,
    ) -> None:
        if not api_key:
            raise ValueError("VLM API key (VLM_API_KEY or OPENAI_API_KEY) must be set")
        if not vlm_model:
            raise ValueError("VLM_MODEL must be non-empty")
        self._vlm_model = vlm_model
        self._max_tokens = max_tokens
        self._max_retries = max(0, max_retries)
        self._retry_base_seconds = retry_base_seconds
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
        )

    @property
    def model_id(self) -> str:
        return self._vlm_model

    async def describe_page(
        self,
        *,
        image_png: bytes,
        page_number: int,
    ) -> str:
        """Describe charts/figures on a rendered PDF page PNG, or return 'NO_VISUAL_DATA'."""
        b64 = base64.b64encode(image_png).decode("ascii")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _VLM_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Extract all visual chart, figure, and readable embedded-image text "
                            f"data from page {page_number}."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            },
        ]

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client.chat.completions.create(
                    model=self._vlm_model,
                    temperature=0.0,
                    max_tokens=self._max_tokens,
                    extra_body={"reasoning": {"effort": "none"}},
                    messages=messages,  # type: ignore[arg-type]
                )
                if not resp.choices:
                    return ""
                return (resp.choices[0].message.content or "").strip()
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise
                await asyncio.sleep(self._retry_base_seconds * (2**attempt))
        if last_exc is not None:
            raise last_exc
        return ""


def make_visual_describer(settings: AppSettings) -> OpenAIVisionDescriber | None:
    """Build an OpenAIVisionDescriber when VLM_MODEL and an API key are configured."""
    if not settings.vlm_model or not settings.resolved_vlm_api_key:
        return None
    return OpenAIVisionDescriber(
        api_key=settings.resolved_vlm_api_key,
        base_url=settings.resolved_vlm_base_url,
        vlm_model=settings.vlm_model,
    )


def _parse_rerank_item(item: Any, *, doc_count: int) -> RerankResult | None:
    if not isinstance(item, dict):
        return None
    idx = item.get("index")
    score = item.get("relevance_score")
    if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < doc_count):
        return None
    if isinstance(score, bool) or not isinstance(score, int | float):
        return None
    return RerankResult(index=idx, relevance_score=float(score))


def _parse_rerank_results(payload: Any, *, doc_count: int) -> list[RerankResult]:
    if not isinstance(payload, dict):
        return []
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        return []
    parsed = [
        res
        for item in raw_results
        if (res := _parse_rerank_item(item, doc_count=doc_count)) is not None
    ]
    parsed.sort(key=lambda r: r.relevance_score, reverse=True)
    seen: set[int] = set()
    deduped: list[RerankResult] = []
    for res in parsed:
        if res.index not in seen:
            seen.add(res.index)
            deduped.append(res)
    return deduped


class OpenRouterReranker:
    """Narrow ChunkReranker backed by OpenRouter's /api/v1/rerank endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        rerank_model: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_base_seconds: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("Rerank API key (RERANK_API_KEY or OPENAI_API_KEY) must be set")
        if not rerank_model:
            raise ValueError("RERANK_MODEL must be non-empty")
        self._rerank_model = rerank_model
        self._api_key = api_key
        self._endpoint = f"{base_url.rstrip('/')}/rerank"
        self._max_retries = max(0, max_retries)
        self._retry_base_seconds = retry_base_seconds
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds,
            transport=transport,
        )

    @property
    def model_id(self) -> str:
        return self._rerank_model

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int,
    ) -> list[RerankResult]:
        """Post candidate documents to /rerank and return sorted, deduplicated RerankResults."""
        if not documents or top_n <= 0:
            return []

        payload = {
            "model": self._rerank_model,
            "query": query,
            "documents": list(documents),
            "top_n": min(top_n, len(documents)),
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        response_json = await self._post_with_retry(payload, headers=headers)
        return _parse_rerank_results(response_json, doc_count=len(documents))

    async def _post_with_retry(
        self,
        payload: dict[str, Any],
        *,
        headers: dict[str, str],
    ) -> Any:
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client.post(self._endpoint, json=payload, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= self._max_retries:
                    raise RuntimeError(f"Rerank transport failed: {exc}") from exc
                await asyncio.sleep(self._retry_base_seconds * (2**attempt))
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt >= self._max_retries:
                    raise RuntimeError(
                        f"Rerank request failed with HTTP {resp.status_code}: {resp.text[:200]}"
                    )
                await asyncio.sleep(self._retry_base_seconds * (2**attempt))
                continue

            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Rerank request rejected with HTTP {resp.status_code}: {resp.text[:200]}"
                )

            try:
                return resp.json()
            except ValueError as exc:
                raise RuntimeError(f"Rerank response was not valid JSON: {exc}") from exc

        raise RuntimeError("Rerank request exhausted retries")


def make_reranker(settings: AppSettings) -> OpenRouterReranker | None:
    """Build an OpenRouterReranker when RERANK_MODEL and an API key are configured."""
    if not settings.rerank_model or not settings.resolved_rerank_api_key:
        return None
    return OpenRouterReranker(
        api_key=settings.resolved_rerank_api_key,
        base_url=settings.resolved_rerank_base_url,
        rerank_model=settings.rerank_model,
    )


def _write_bytes_atomic(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.stem}.{os.getpid()}.{uuid4().hex}.tmp"
    tmp_path.write_bytes(data)
    tmp_path.replace(path)


class DirectoryPdfPageImageStore:
    """Renders 1-indexed PDF pages from `<pdf_dir>/<doc_id>.pdf` or nested domain subdirs to PNG bytes."""

    def __init__(
        self,
        pdf_dir: pathlib.Path,
        *,
        cache_dir: pathlib.Path | None = None,
        dpi: int = 180,
    ) -> None:
        self._pdf_dir = pdf_dir.resolve()
        self._cache_dir = cache_dir
        self._dpi = dpi
        self._visual_cache: dict[tuple[str, int], bool] = {}
        self._pdf_index: dict[str, pathlib.Path] | None = None

    def _is_valid_request(self, doc_id: str, page_number: int) -> bool:
        return bool(
            doc_id
            and page_number >= 1
            and "/" not in doc_id
            and "\\" not in doc_id
            and ".." not in doc_id
        )

    def _get_pdf_index(self) -> dict[str, pathlib.Path]:
        if self._pdf_index is not None:
            return self._pdf_index
        index: dict[str, pathlib.Path] = {}
        if self._pdf_dir.is_dir():
            for candidate in sorted(self._pdf_dir.rglob("*.pdf")):
                if candidate.name.startswith("."):
                    continue
                resolved = candidate.resolve()
                if resolved.is_relative_to(self._pdf_dir) and resolved.is_file():
                    index.setdefault(candidate.stem, resolved)
        self._pdf_index = index
        return index

    def _resolve_pdf_path(self, doc_id: str, page_number: int) -> pathlib.Path | None:
        if not self._is_valid_request(doc_id, page_number):
            return None
        direct = (self._pdf_dir / f"{doc_id}.pdf").resolve()
        if direct.is_relative_to(self._pdf_dir) and direct.is_file():
            return direct
        indexed = self._get_pdf_index().get(doc_id)
        if indexed is not None and indexed.is_relative_to(self._pdf_dir) and indexed.is_file():
            return indexed
        return None

    def has_visual_elements(self, doc_id: str, page_number: int) -> bool:
        """Return True when the PDF page has non-trivial raster images or vector chart drawings."""
        key = (doc_id, page_number)
        cached = self._visual_cache.get(key)
        if cached is not None:
            return cached

        pdf_path = self._resolve_pdf_path(doc_id, page_number)
        if pdf_path is None:
            self._visual_cache[key] = False
            return False

        import pymupdf

        has_visual = False
        try:
            with pymupdf.open(pdf_path) as doc:
                if page_number <= len(doc):
                    pg = doc[page_number - 1]
                    page_area = max(1.0, float(pg.rect.width * pg.rect.height))
                    has_big_img = any(
                        (float(rect.width * rect.height) / page_area) >= 0.02
                        for img in pg.get_images(full=True)
                        for rect in pg.get_image_rects(img[0])
                    )
                    has_visual = has_big_img or len(pg.get_drawings()) >= 20
        except Exception:
            has_visual = False

        self._visual_cache[key] = has_visual
        return has_visual

    def _cache_path(self, doc_id: str, page_number: int) -> pathlib.Path | None:
        if self._cache_dir is None:
            return None
        safe_doc_id = _SAFE_DOC_ID_RE.sub("_", doc_id)
        return self._cache_dir / "page_pngs" / f"{safe_doc_id}_p{page_number}_dpi{self._dpi}.png"

    def load_page_png(self, doc_id: str, page_number: int) -> bytes | None:
        """Return PNG bytes for 1-indexed page_number of doc_id, or None if unavailable."""
        if not self._is_valid_request(doc_id, page_number):
            return None

        cache_path = self._cache_path(doc_id, page_number)
        if cache_path is not None and cache_path.is_file():
            with contextlib.suppress(OSError):
                return cache_path.read_bytes()

        pdf_path = self._resolve_pdf_path(doc_id, page_number)
        if pdf_path is None:
            return None

        import pymupdf

        try:
            with pymupdf.open(pdf_path) as doc:
                if page_number > len(doc):
                    return None
                pixmap = doc[page_number - 1].get_pixmap(dpi=self._dpi)
                png_bytes = bytes(pixmap.tobytes("png"))
        except Exception:
            return None

        if cache_path is not None:
            with contextlib.suppress(OSError):
                _write_bytes_atomic(cache_path, png_bytes)
        return png_bytes


class OpenAIQueryVisualReader:
    """Narrow QueryVisualReader backed by openai.AsyncOpenAI multimodal chat completions."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        vlm_model: str,
        timeout_seconds: float = 20.0,
        max_tokens: int = 2048,
        max_retries: int = 0,
        retry_base_seconds: float = 2.0,
        disable_reasoning: bool = False,
    ) -> None:
        if not api_key:
            raise ValueError("VLM API key (VLM_API_KEY or OPENAI_API_KEY) must be set")
        if not vlm_model:
            raise ValueError("QUERY_VLM_MODEL must be non-empty")
        self._vlm_model = vlm_model
        self._max_tokens = max_tokens
        self._max_retries = max(0, max_retries)
        self._retry_base_seconds = retry_base_seconds
        self._disable_reasoning = disable_reasoning
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
        )

    @property
    def model_id(self) -> str:
        return self._vlm_model

    async def read_visual_pages(
        self,
        *,
        query: str,
        pages: Sequence[tuple[str, int, bytes]],
    ) -> str:
        """Inspect rendered (doc_id, page_number, png_bytes) pages to answer query."""
        if not pages:
            return ""

        content_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Question: {query}\n\n"
                    "Inspect the attached original PDF page image(s) carefully and report all "
                    "exact visual facts needed to answer the question, citing (doc_id, page_number)."
                ),
            }
        ]
        for doc_id, page_number, image_png in pages:
            b64 = base64.b64encode(image_png).decode("ascii")
            content_parts.append(
                {"type": "text", "text": f"Page image for ({doc_id}, page {page_number}):"}
            )
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _QUERY_VLM_SYSTEM_PROMPT},
            {"role": "user", "content": content_parts},
        ]
        kwargs: dict[str, Any] = {
            "model": self._vlm_model,
            "temperature": 0.0,
            "max_tokens": self._max_tokens,
            "messages": messages,
        }
        if self._disable_reasoning:
            kwargs["extra_body"] = {"reasoning": {"effort": "none"}}

        last_err: ProviderError | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client.chat.completions.create(**kwargs)
                if not resp.choices:
                    return ""
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                err = _translate_provider_error(exc, model_id=self._vlm_model)
                last_err = err
                if not err.retryable or attempt >= self._max_retries:
                    raise err from exc
                await asyncio.sleep(self._retry_base_seconds * (2**attempt))
        if last_err is not None:
            raise last_err
        return ""


def make_query_visual_reader(settings: AppSettings) -> OpenAIQueryVisualReader | None:
    """Build an OpenAIQueryVisualReader when QUERY_VLM_MODEL and an API key are configured."""
    if not settings.query_vlm_model or not settings.resolved_vlm_api_key:
        return None
    return OpenAIQueryVisualReader(
        api_key=settings.resolved_vlm_api_key,
        base_url=settings.resolved_vlm_base_url,
        vlm_model=settings.query_vlm_model,
        timeout_seconds=settings.query_vlm_timeout_seconds,
        disable_reasoning=settings.disable_reasoning_tokens,
    )


def make_page_image_store(
    settings: AppSettings,
    *,
    pdf_dir: pathlib.Path | None = None,
) -> DirectoryPdfPageImageStore | None:
    """Build a DirectoryPdfPageImageStore when a source PDF directory is configured."""
    resolved_pdf_dir = pdf_dir or (
        pathlib.Path(settings.pdf_source_dir) if settings.pdf_source_dir else None
    )
    if resolved_pdf_dir is None:
        return None
    cache_dir = pathlib.Path(settings.parse_cache_dir) if settings.parse_cache_dir else None
    return DirectoryPdfPageImageStore(
        pdf_dir=resolved_pdf_dir,
        cache_dir=cache_dir,
    )
