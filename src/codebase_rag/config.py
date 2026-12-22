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

# Ollama generation. Default is the 3B code model: it fits entirely in this
# box's 4GB GPU (the 7B spills to CPU and prefill over a RAG-sized context
# crawls), which keeps single answers snappy and the eval harness's 50+ runs
# tractable. Override with CRAG_OLLAMA_MODEL=qwen2.5-coder:7b for higher quality.
OLLAMA_URL = os.environ.get("CRAG_OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("CRAG_OLLAMA_MODEL", "qwen2.5-coder:3b")

# Generation backend: "ollama" (local, default) or "openai" — any
# OpenAI-compatible chat-completions API. The hosted demo uses Gemini through
# Google's OpenAI-compatible endpoint, since free hosts have no GPU for Ollama.
LLM_PROVIDER = os.environ.get("CRAG_LLM_PROVIDER", "ollama")
LLM_BASE_URL = os.environ.get(
    "CRAG_LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"
)
# No default: hosted model names change often — set it to one your key can use.
LLM_MODEL = os.environ.get("CRAG_LLM_MODEL", "")
LLM_API_KEY = os.environ.get("CRAG_LLM_API_KEY") or os.environ.get("GEMINI_API_KEY", "")


def default_model() -> str:
    """The model name generation uses when the caller doesn't pick one."""
    return OLLAMA_MODEL if LLM_PROVIDER == "ollama" else LLM_MODEL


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
