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

# Qdrant.
QDRANT_URL = os.environ.get("CRAG_QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.environ.get("CRAG_QDRANT_COLLECTION", "flask_chunks")

# Ollama generation. Default is the 3B code model: it fits entirely in this
# box's 4GB GPU (the 7B spills to CPU and prefill over a RAG-sized context
# crawls), which keeps single answers snappy and the eval harness's 50+ runs
# tractable. Override with CRAG_OLLAMA_MODEL=qwen2.5-coder:7b for higher quality.
OLLAMA_URL = os.environ.get("CRAG_OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("CRAG_OLLAMA_MODEL", "qwen2.5-coder:3b")
