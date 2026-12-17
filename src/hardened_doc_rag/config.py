"""Boundary configuration parsed once at startup via Pydantic Settings."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from hardened_doc_rag.types import VECTOR_DIMENSIONS, RelevanceThresholds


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

    # Optional separate LLM-as-a-Judge endpoint/model (falls back to generator LLM settings)
    judge_api_key: str | None = Field(default=None)
    judge_base_url: str | None = Field(default=None)
    judge_model: str | None = Field(default=None)

    # Optional separate embedding endpoint (falls back to openai_api_key / openai_base_url)
    embedding_api_key: str | None = Field(default=None)
    embedding_base_url: str | None = Field(default=None)
    embedding_model: str = Field(default="qwen/qwen3-embedding-8b")
    embedding_dimensions: int = Field(default=VECTOR_DIMENSIONS)

    # Optional VLM endpoint for chart/figure extraction on image-bearing pages
    vlm_api_key: str | None = Field(default=None)
    vlm_base_url: str | None = Field(default=None)
    vlm_model: str | None = Field(default="nvidia/nemotron-3.5-super-vl:free")
    query_vlm_model: str | None = Field(default="qwen/qwen4-35b-a3b")
    pdf_source_dir: str | None = Field(default=None)

    # Optional reranker endpoint for second-stage cross-encoder scoring (V3_HARDENED)
    rerank_api_key: str | None = Field(default=None)
    rerank_base_url: str | None = Field(default=None)
    rerank_model: str | None = Field(default="cohere/rerank-5-fast")

    # Access control & demo rate limits
    magic_token: str = Field(default="")
    session_secret: str = Field(default="")
    per_session_limit: int = Field(default=15, ge=1)
    per_session_window_seconds: int = Field(default=600, ge=1)
    daily_global_budget: int = Field(default=150, ge=1)

    # Optional disk cache for extracted PDF Markdown pages (avoids re-running Docling)
    parse_cache_dir: str | None = Field(default=None)

    # Deterministic refusal gate thresholds
    min_dense_similarity: float = Field(default=0.38, ge=0.0, le=1.0)
    lexical_rescue_dense_floor: float = Field(default=0.22, ge=0.0, le=1.0)
    lexical_rescue_min_bm25: float = Field(default=0.28, ge=0.0)
    min_rerank_score: float = Field(default=0.05, ge=0.0, le=1.0)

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
    def relevance_thresholds(self) -> RelevanceThresholds:
        return RelevanceThresholds(
            min_dense_similarity=self.min_dense_similarity,
            lexical_rescue_dense_floor=self.lexical_rescue_dense_floor,
            lexical_rescue_min_bm25=self.lexical_rescue_min_bm25,
            min_rerank_score=self.min_rerank_score,
        )
