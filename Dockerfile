# One image for the three PropDoc services of compose.yaml: api, worker and mcp (the command differs).
#   docker compose up --build        everything; see compose.yaml
# Order matters for the build cache: the dependencies (pyproject.toml, uv.lock) are installed before the code
# is copied, so a change of the code does not reinstall them; the reranker is downloaded once, into the image.

FROM python:3.12.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 1. dependencies only (cached until pyproject.toml or uv.lock change)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# 2. the code and the committed data (.dockerignore keeps out secrets, local documents and caches)
COPY . .
RUN uv sync --locked --no-dev

# 3. the reranker of the search (about 0.6 GB), so that no container downloads it at start-up
RUN python -c "from propdoc.retrieval.search import Reranker; Reranker()"

# run as an ordinary user; the embedding cache and logs/ (volumes in compose) must be writable by it
RUN useradd --create-home --uid 1000 propdoc \
    && mkdir -p data/cache/embeddings logs \
    && chown -R propdoc:propdoc data/cache logs
USER propdoc

EXPOSE 8000 8765
# exec form: uvicorn gets SIGTERM directly and runs the lifespan's shutdown (closes the clients)
CMD ["uvicorn", "propdoc.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
