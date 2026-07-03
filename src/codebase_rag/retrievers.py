"""Retriever factory — one name per pipeline config, for the eval comparison.

Centralizes construction so `crag eval`, `crag ask`, and tests all build the same
pipelines. Each name maps to a config label that lands in the results table.
"""

from __future__ import annotations

from codebase_rag.chunking import Chunk
from codebase_rag.config import CHUNKS_PATH, QDRANT_COLLECTION
from codebase_rag.ingest import read_chunks
from codebase_rag.retrieve import Retriever

# name -> human-readable config label for the metrics table.
CONFIG_LABELS = {
    "dense": "AST chunking, dense only",
    "bm25": "AST chunking, BM25 only",
    "hybrid": "AST chunking, hybrid (dense+BM25)",
    "rerank": "AST chunking, hybrid + rerank",
}


def build_retriever(
    name: str,
    *,
    chunks: list[Chunk] | None = None,
    collection: str = QDRANT_COLLECTION,
) -> Retriever:
    """Construct a retriever pipeline by name. Loads chunks lazily for sparse paths."""
    from codebase_rag.retrieve import DenseRetriever

    def _chunks() -> list[Chunk]:
        return chunks if chunks is not None else read_chunks(CHUNKS_PATH)

    if name == "dense":
        return DenseRetriever(collection=collection)
    if name == "bm25":
        from codebase_rag.sparse import BM25Retriever

        return BM25Retriever(_chunks())
    if name in ("hybrid", "rerank"):
        from codebase_rag.fuse import HybridRetriever
        from codebase_rag.sparse import BM25Retriever

        hybrid = HybridRetriever([DenseRetriever(collection=collection), BM25Retriever(_chunks())])
        if name == "hybrid":
            return hybrid
        from codebase_rag.rerank import RerankingRetriever

        return RerankingRetriever(hybrid)
    raise ValueError(f"Unknown retriever config: {name!r} (choose from {list(CONFIG_LABELS)})")
