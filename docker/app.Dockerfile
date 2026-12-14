FROM ghcr.io/astral-sh/uv:0.13.7 AS uv

FROM python:3.12.16-slim-bookworm

COPY --from=uv /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src:/app \
    FASTEMBED_CACHE_PATH=/opt/models

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

ARG EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBEDDING_MODEL}', cache_dir='/opt/models')"

COPY src ./src
COPY evalkit ./evalkit
COPY configs ./configs
COPY prompts ./prompts
COPY data ./data
COPY tests ./tests

ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT}

EXPOSE 8000
CMD ["uvicorn", "nimbus.agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
