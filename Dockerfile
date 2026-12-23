# Hosted demo image: FastAPI + UI, embedded Qdrant, Gemini for generation.
#
# Everything the app reads at runtime (chunks, vector index, embedding model,
# Flask's source for the code browser) is built into the image, so the container
# needs no services besides the LLM API.
# Deployed to Google Cloud Run (deploy/cloudrun/deploy.sh); runs anywhere:
#
#   docker build -t codebase-rag .
#   docker run -p 8080:8080 -e GEMINI_API_KEY=... -e CRAG_LLM_MODEL=... codebase-rag
#
# Three stages, ordered so the slow step is cached:
#   base  - OS, uv, Python deps (changes only with pyproject.toml / uv.lock)
#   index - chunks + embeddings + vector index. Embedding on CPU takes 10-20 min
#           (ModernBERT is slow on long inputs without a GPU), so this stage copies
#           ONLY the modules that determine the index. UI/API edits reuse it.
#   final - the app, with the index stage's outputs copied in.

FROM python:3.12-slim AS base

RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1
WORKDIR /home/user/app

# Dependencies, from the lockfile, but with CPU-only torch: the CUDA build and
# its nvidia-* wheels add several GB and there is no GPU on the host anyway.
COPY --chown=user pyproject.toml uv.lock README.md ./
RUN uv venv .venv --python /usr/local/bin/python3.12 \
 && uv export --frozen --no-dev --no-hashes --no-annotate --no-header --no-emit-project \
        --extra retrieval --extra serve -o /tmp/requirements.txt \
 && TORCH=$(grep -E '^torch==' /tmp/requirements.txt | cut -d' ' -f1) \
 && grep -vE '^(torch|triton|nvidia-|cuda-)' /tmp/requirements.txt > /tmp/requirements-cpu.txt \
 && uv pip install --python .venv "$TORCH" --index-url https://download.pytorch.org/whl/cpu \
 && uv pip install --python .venv -r /tmp/requirements-cpu.txt
ENV PATH=/home/user/app/.venv/bin:$PATH


FROM base AS index

# Only what decides the chunks and their vectors. Keep this list in sync with the
# import closure of ingest.py + index.py; anything else here would needlessly
# invalidate the cached index.
COPY --chown=user src/codebase_rag/__init__.py src/codebase_rag/config.py \
     src/codebase_rag/qdrant.py src/codebase_rag/ingest.py \
     src/codebase_rag/embed.py src/codebase_rag/index.py ./src/codebase_rag/
COPY --chown=user src/codebase_rag/chunking ./src/codebase_rag/chunking
ENV PYTHONPATH=/home/user/app/src \
    CRAG_QDRANT_URL=/home/user/app/data/qdrant

# Same pinned Flask commit the eval set uses. Also downloads the embedding model
# into HF_HOME. Small batches: on CPU, padding long chunks to a shared length
# costs far more than it saves (batch 4 was ~2x faster than 64 here).
RUN git clone --depth 1 --branch 3.1.0 https://github.com/pallets/flask.git corpus/flask \
 && test "$(git -C corpus/flask rev-parse HEAD)" = "$(python -c 'from codebase_rag.config import FLASK_COMMIT; print(FLASK_COMMIT)')" \
 && python -c 'from codebase_rag.config import CHUNKS_PATH, FLASK_DIR; \
from codebase_rag.ingest import ingest_repo, read_chunks, write_chunks; \
from codebase_rag.index import build_index; \
print(write_chunks(ingest_repo(FLASK_DIR), CHUNKS_PATH), "chunks"); \
print(build_index(read_chunks(CHUNKS_PATH), batch_size=4), "vectors indexed")' \
 && find corpus/flask -mindepth 1 -maxdepth 1 ! -name src -exec rm -rf {} +


FROM base AS final

# Editable install: config.py locates corpus/ and data/ relative to the source tree.
COPY --chown=user src ./src
RUN uv pip install --python .venv --no-deps -e .

# Index outputs. Flask's src/ stays: the UI's code browser serves those files.
COPY --from=index --chown=user /home/user/app/data ./data
COPY --from=index --chown=user /home/user/app/corpus ./corpus
COPY --from=index --chown=user /home/user/.cache/huggingface /home/user/.cache/huggingface

# Runtime: no Hub calls (model is baked in), Gemini via its OpenAI-compatible
# API, no reranker (second model in RAM, and not the best-measured config), and a
# per-IP cap on /api/ask so one visitor can't drain the free LLM quota.
# Supply GEMINI_API_KEY (secret) and CRAG_LLM_MODEL (variable) at run time.
ENV CRAG_QDRANT_URL=/home/user/app/data/qdrant \
    HF_HUB_OFFLINE=1 \
    CRAG_LLM_PROVIDER=openai \
    CRAG_API_CONFIGS=dense,bm25,hybrid \
    CRAG_ASK_RATE_LIMIT_PER_HOUR=20 \
    CRAG_TRUSTED_PROXY_HOPS=1

# Cloud Run tells the container which port to serve on via $PORT.
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn codebase_rag.api:app --host 0.0.0.0 --port ${PORT:-8080}"]
