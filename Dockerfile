# Hosted demo image: FastAPI + UI, embedded Qdrant, Gemini for generation.
#
# Everything the app reads at runtime (chunks, vector index, embedding model) is
# built into the image, so the container needs no services besides the LLM API.
# Deployed to Google Cloud Run (deploy/cloudrun/deploy.sh); runs anywhere:
#
#   docker build -t codebase-rag .
#   docker run -p 8080:8080 -e GEMINI_API_KEY=... -e CRAG_LLM_MODEL=... codebase-rag

FROM python:3.12-slim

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

# Editable install: config.py locates corpus/ and data/ relative to the source tree.
COPY --chown=user src ./src
RUN uv pip install --python .venv --no-deps -e .

# Build chunks + vector index at image-build time, against the same pinned Flask
# commit the eval set uses. This also downloads the embedding model into HF_HOME.
ENV CRAG_QDRANT_URL=/home/user/app/data/qdrant
RUN git clone --depth 1 --branch 3.1.0 https://github.com/pallets/flask.git corpus/flask \
 && test "$(git -C corpus/flask rev-parse HEAD)" = "$(python -c 'from codebase_rag.config import FLASK_COMMIT; print(FLASK_COMMIT)')" \
 && crag ingest \
 && crag index \
 && rm -rf corpus

# Runtime: no Hub calls (model is baked in), Gemini via its OpenAI-compatible
# API, no reranker (second model in RAM, and not the best-measured config), and a
# per-IP cap on /api/ask so one visitor can't drain the free LLM quota.
# Supply GEMINI_API_KEY (secret) and CRAG_LLM_MODEL (variable) at run time.
ENV HF_HUB_OFFLINE=1 \
    CRAG_LLM_PROVIDER=openai \
    CRAG_API_CONFIGS=dense,bm25,hybrid \
    CRAG_ASK_RATE_LIMIT_PER_HOUR=20 \
    CRAG_TRUSTED_PROXY_HOPS=1

# Cloud Run tells the container which port to serve on via $PORT.
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn codebase_rag.api:app --host 0.0.0.0 --port ${PORT:-8080}"]
