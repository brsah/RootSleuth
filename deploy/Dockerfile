FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/models PATH=/app/.venv/bin:$PATH
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev
COPY .streamlit ./.streamlit
COPY alembic.ini ./
COPY migrations ./migrations
COPY prompts ./prompts
COPY seed ./seed
COPY evals ./evals
COPY deploy ./deploy
# A local embedding model is downloaded now, so the first incident doesn't wait for it.
ARG EMBEDDING_PROVIDER=openai
RUN mkdir -p /models \
 && if [ "$EMBEDDING_PROVIDER" = fastembed ]; then \
      python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"; \
    fi \
 && useradd --create-home copilot \
 && mkdir -p scenarios evals/results \
 && chown -R copilot /models evals/results scenarios
USER copilot
EXPOSE 8000
CMD ["uvicorn", "copilot.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
