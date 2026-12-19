FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.3 /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    CHAINLIT_APP_ROOT=/app \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock AGENTS.md ./
RUN uv sync --frozen --no-dev --extra ui --no-install-project

COPY src ./src
COPY sql ./sql
COPY .chainlit/config.toml ./.chainlit/config.toml
RUN uv sync --frozen --no-dev --extra ui

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/.chainlit /app/.files \
    && chown -R appuser:appuser /app/.chainlit /app/.files

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

CMD ["hardened-rag", "serve", "--host", "0.0.0.0", "--port", "8000"]
