"""Central configuration and well-known paths.

Kept deliberately small and explicit — every stage of the pipeline imports paths
from here so the corpus, chunk output, and index locations never drift apart.
"""

from __future__ import annotations

from pathlib import Path

# Repo root = two parents up from this file (src/codebase_rag/config.py).
ROOT = Path(__file__).resolve().parents[2]

CORPUS_DIR = ROOT / "corpus"
DATA_DIR = ROOT / "data"

# Default target repo for the MVP. The eval set is pinned to this exact commit,
# so bumping the SHA means re-validating every eval question's line ranges.
FLASK_DIR = CORPUS_DIR / "flask"
# pallets/flask 3.1.0 release tag.
FLASK_COMMIT = "ab8149664182b662453a563161aa89013c806dc9"

# Where ingestion writes chunks.
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
# Fixed-size chunks + collection: the baseline for the AST-vs-fixed comparison.
CHUNKS_FIXED_PATH = DATA_DIR / "chunks_fixed.jsonl"
QDRANT_COLLECTION_FIXED = "flask_chunks_fixed"

# The eval set — version-controlled (NOT under data/), pinned to FLASK_COMMIT.
EVALSET_DIR = ROOT / "evalset"
FLASK_EVALSET_PATH = EVALSET_DIR / "flask_3.1.0.json"
EVAL_REPORTS_DIR = DATA_DIR / "eval_reports"

# Languages we currently parse. Extension -> tree-sitter language name.
LANGUAGE_BY_EXT = {
    ".py": "python",
}

# --- Retrieval / generation -------------------------------------------------
import os  # noqa: E402

# Dense embedding model. Code-capable and, crucially, a natively-supported
# architecture (ModernBERT) — the code-tuned jina remote-code model breaks on
# transformers 5.x. 8192-token context, so it comfortably covers our chunk cap.
EMBED_MODEL = os.environ.get("CRAG_EMBED_MODEL", "Alibaba-NLP/gte-modernbert-base")

# Cross-encoder reranker. Native XLM-R architecture (no remote-code breakage),
# strong on retrieval reranking, fits the 4GB GPU.
RERANK_MODEL = os.environ.get("CRAG_RERANK_MODEL", "BAAI/bge-reranker-base")

# Qdrant. An http(s) URL means a Qdrant server; anything else is treated as a
# local directory and opened in qdrant-client's embedded mode (no server) — that
# is how the hosted demo runs, since 433 chunks don't need a database service.
QDRANT_URL = os.environ.get("CRAG_QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.environ.get("CRAG_QDRANT_COLLECTION", "flask_chunks")

# Both backends use Chat Completions. Keep the local and hosted defaults
# separate so a missing URL never moves a local request to the hosted demo.
LLM_PROVIDER = os.environ.get("CRAG_LLM_PROVIDER", "ollama")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def default_model(provider: str = LLM_PROVIDER) -> str:
    if provider == "ollama":
        # Keep the old variable for one release. The 3B model fits a 4GB GPU.
        return os.getenv("CRAG_LLM_MODEL") or os.getenv("CRAG_OLLAMA_MODEL") or "qwen2.5-coder:3b"
    return os.getenv("CRAG_LLM_MODEL", "")


def generation_endpoint(provider: str) -> tuple[str, str]:
    """Return the API root and its own credential, if configured."""
    if provider == "ollama":
        root = (os.getenv("CRAG_OLLAMA_URL") or "http://localhost:11434").rstrip("/")
        return root.removesuffix("/v1") + "/v1", ""
    if provider != "openai":
        raise ValueError(f"Unknown CRAG_LLM_PROVIDER {provider!r} (use 'ollama' or 'openai')")

    root = os.getenv("CRAG_LLM_BASE_URL", GEMINI_BASE_URL).strip().rstrip("/")
    if not root:
        raise ValueError("CRAG_LLM_BASE_URL must not be blank")
    key = os.getenv("CRAG_LLM_API_KEY", "")
    if root == GEMINI_BASE_URL:
        key = key or os.getenv("GEMINI_API_KEY", "")
    return root, key


# --- Hosted-demo guards -------------------------------------------------------
# Retriever configs the API serves. The demo drops "rerank" (a second model in
# RAM, and not the best-measured config).
API_CONFIGS = [
    c.strip()
    for c in os.environ.get("CRAG_API_CONFIGS", "dense,bm25,hybrid,rerank").split(",")
    if c.strip()
]
# Max /api/ask calls per client IP per hour (0 = unlimited). Protects the free
# LLM quota from a single visitor.
ASK_RATE_LIMIT_PER_HOUR = int(os.environ.get("CRAG_ASK_RATE_LIMIT_PER_HOUR", "0"))
# How many X-Forwarded-For entries, counted from the right, were appended by
# proxies we trust. The client can put anything in the header, but each proxy
# appends what it saw, so the trustworthy client IP is that many from the end.
# Cloud Run's front end appends one; 0 = no proxy, use the socket address.
TRUSTED_PROXY_HOPS = int(os.environ.get("CRAG_TRUSTED_PROXY_HOPS", "0"))
