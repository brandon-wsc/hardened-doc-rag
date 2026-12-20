"""Boundary configuration parsed once at startup via Pydantic Settings."""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from hardened_doc_rag.types import VECTOR_DIMENSIONS, GenerationPolicy, RelevanceThresholds

# Domain default instances keep AppSettings field defaults aligned with their projections.
_RELEVANCE_DEFAULTS = RelevanceThresholds()
_POLICY_DEFAULTS = GenerationPolicy()


class AppSettings(BaseSettings):
    """Validated runtime configuration supporting OpenAI and OpenRouter endpoints."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="postgresql://rag:rag_dev_password@localhost:5432/hardened_doc_rag"
    )

    # OpenAI-compatible LLM configuration (works with OpenRouter via OPENAI_BASE_URL)
    openai_api_key: str = Field(default="")
    openai_base_url: str = Field(default="https://openrouter.ai/api/v1")
    llm_model: str = Field(default="deepseek/deepseek-v4.1-flash-1017")
    fallback_llm_models: str = Field(default="")
    disable_reasoning_tokens: bool = Field(default=True)
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    llm_max_tokens: int = Field(default=8192, ge=256)

    # Optional separate LLM-as-a-Judge endpoint/model (falls back to generator LLM settings)
    judge_api_key: str | None = Field(default=None)
    judge_base_url: str | None = Field(default=None)
    judge_model: str | None = Field(default=None)

    # Optional separate embedding endpoint (falls back to openai_api_key / openai_base_url)
    embedding_api_key: str | None = Field(default=None)
    embedding_base_url: str | None = Field(default=None)
    embedding_model: str = Field(default="qwen/qwen3-embedding-8b")
    embedding_dimensions: int = Field(default=VECTOR_DIMENSIONS)
    embed_batch_size: int = Field(default=64, ge=1, le=512)
    embed_concurrency: int = Field(default=4, ge=1, le=32)

    # Optional VLM endpoint for chart/figure extraction on image-bearing pages
    vlm_api_key: str | None = Field(default=None)
    vlm_base_url: str | None = Field(default=None)
    vlm_model: str | None = Field(default="qwen/qwen4-35b-a3b")
    query_vlm_model: str | None = Field(default="qwen/qwen4-35b-a3b")
    pdf_source_dir: str | None = Field(default=None)

    # Optional reranker endpoint for second-stage cross-encoder scoring (V3_HARDENED)
    rerank_api_key: str | None = Field(default=None)
    rerank_base_url: str | None = Field(default=None)
    rerank_model: str | None = Field(default="cohere/rerank-5-fast")

    # Access control & demo rate limits
    magic_token: str = Field(default="")
    access_password: str | None = Field(default=None)
    session_secret: str = Field(default="")
    secure_cookies: bool = Field(default=False)
    per_session_limit: int = Field(default=15, ge=1)
    per_session_window_seconds: int = Field(default=600, ge=1)
    daily_global_budget: int = Field(default=150, ge=1)
    login_max_failures: int = Field(default=5, ge=1)
    login_failure_window_seconds: int = Field(default=300, ge=1)

    @field_validator("access_password", mode="before")
    @classmethod
    def _blank_access_password_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value

    # Optional disk cache for extracted PDF Markdown pages (avoids re-running Docling)
    parse_cache_dir: str | None = Field(default=None)
    ingest_persist_batch_pages: int = Field(default=32, ge=1, le=256)

    # Deterministic refusal gate thresholds
    min_dense_similarity: float = Field(
        default=_RELEVANCE_DEFAULTS.min_dense_similarity, ge=0.0, le=1.0
    )
    lexical_rescue_dense_floor: float = Field(
        default=_RELEVANCE_DEFAULTS.lexical_rescue_dense_floor, ge=0.0, le=1.0
    )
    lexical_rescue_min_bm25: float = Field(
        default=_RELEVANCE_DEFAULTS.lexical_rescue_min_bm25, ge=0.0
    )
    min_rerank_score: float = Field(
        default=_RELEVANCE_DEFAULTS.min_rerank_score, ge=0.0, le=1.0
    )

    # Generator fault-tolerance & tail-latency policy
    gen_total_deadline_seconds: float = Field(
        default=_POLICY_DEFAULTS.total_deadline_seconds, gt=0.0
    )
    gen_ttft_timeout_seconds: float = Field(
        default=_POLICY_DEFAULTS.ttft_timeout_seconds, gt=0.0
    )
    gen_chunk_timeout_seconds: float = Field(
        default=_POLICY_DEFAULTS.chunk_timeout_seconds, gt=0.0
    )
    gen_attempt_timeout_seconds: float = Field(
        default=_POLICY_DEFAULTS.attempt_timeout_seconds, gt=0.0
    )
    gen_hedge_delay_seconds: float | None = Field(
        default=_POLICY_DEFAULTS.hedge_delay_seconds, gt=0.0
    )
    query_vlm_budget_seconds: float = Field(
        default=_POLICY_DEFAULTS.visual_inspection_budget_seconds, gt=0.0
    )
    query_vlm_timeout_seconds: float = Field(default=20.0, gt=0.0)
    gen_max_transport_retries: int = Field(default=_POLICY_DEFAULTS.max_transport_retries, ge=0)
    gen_circuit_failure_threshold: int = Field(
        default=_POLICY_DEFAULTS.circuit_failure_threshold, ge=1
    )
    gen_circuit_cooldown_seconds: float = Field(
        default=_POLICY_DEFAULTS.circuit_cooldown_seconds, gt=0.0
    )
    gen_max_consecutive_whitespace: int = Field(
        default=_POLICY_DEFAULTS.max_consecutive_whitespace, ge=16
    )
    gen_retry_temperature: float = Field(
        default=_POLICY_DEFAULTS.retry_temperature, ge=0.0, le=2.0
    )
    gen_retry_frequency_penalty: float = Field(
        default=_POLICY_DEFAULTS.retry_frequency_penalty, ge=0.0, le=2.0
    )

    @property
    def resolved_judge_api_key(self) -> str:
        return self.judge_api_key or self.openai_api_key

    @property
    def resolved_judge_base_url(self) -> str:
        return self.judge_base_url or self.openai_base_url

    @property
    def resolved_judge_model(self) -> str:
        return self.judge_model or self.llm_model

    @property
    def resolved_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.openai_api_key

    @property
    def resolved_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.openai_base_url

    @property
    def resolved_vlm_api_key(self) -> str:
        return self.vlm_api_key or self.openai_api_key

    @property
    def resolved_vlm_base_url(self) -> str:
        return self.vlm_base_url or self.openai_base_url

    @property
    def resolved_rerank_api_key(self) -> str:
        return self.rerank_api_key or self.openai_api_key

    @property
    def resolved_rerank_base_url(self) -> str:
        return self.rerank_base_url or self.openai_base_url

    @property
    def resolved_fallback_llm_models(self) -> tuple[str, ...]:
        seen: set[str] = {self.llm_model}
        resolved: list[str] = []
        for raw_model in self.fallback_llm_models.split(","):
            model = raw_model.strip()
            if model and model not in seen:
                seen.add(model)
                resolved.append(model)
        return tuple(resolved)

    @property
    def relevance_thresholds(self) -> RelevanceThresholds:
        return RelevanceThresholds(
            min_dense_similarity=self.min_dense_similarity,
            lexical_rescue_dense_floor=self.lexical_rescue_dense_floor,
            lexical_rescue_min_bm25=self.lexical_rescue_min_bm25,
            min_rerank_score=self.min_rerank_score,
        )

    @property
    def generation_policy(self) -> GenerationPolicy:
        return GenerationPolicy(
            total_deadline_seconds=self.gen_total_deadline_seconds,
            ttft_timeout_seconds=self.gen_ttft_timeout_seconds,
            chunk_timeout_seconds=self.gen_chunk_timeout_seconds,
            attempt_timeout_seconds=self.gen_attempt_timeout_seconds,
            hedge_delay_seconds=self.gen_hedge_delay_seconds,
            visual_inspection_budget_seconds=self.query_vlm_budget_seconds,
            max_transport_retries=self.gen_max_transport_retries,
            circuit_failure_threshold=self.gen_circuit_failure_threshold,
            circuit_cooldown_seconds=self.gen_circuit_cooldown_seconds,
            max_consecutive_whitespace=self.gen_max_consecutive_whitespace,
            retry_temperature=self.gen_retry_temperature,
            retry_frequency_penalty=self.gen_retry_frequency_penalty,
        )
