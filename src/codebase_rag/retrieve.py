"""Retrieval.

Step 2 ships the dense retriever only. BM25, fusion, and reranking (step 4) will
add sibling retrievers behind the same `Retriever` protocol and a fusion wrapper,
so the generator and eval harness never change as retrieval gets smarter.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel

from codebase_rag.chunking import Chunk
from codebase_rag.config import QDRANT_COLLECTION, QDRANT_URL
from codebase_rag.embed import Embedder


class Retrieved(BaseModel):
    """A chunk returned by retrieval, with its score and provenance."""

    chunk: Chunk
    score: float
    source: str  # which retriever produced it: "dense" | "bm25" | "hybrid" | "rerank"

    @property
    def citation(self) -> str:
        c = self.chunk
        loc = f"{c.file_path}:{c.start_line}-{c.end_line}"
        return f"{c.symbol} ({loc})" if c.symbol else loc


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[Retrieved]: ...


class DenseRetriever:
    """Cosine-similarity search over chunk embeddings in Qdrant."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        url: str = QDRANT_URL,
        collection: str = QDRANT_COLLECTION,
    ):
        from qdrant_client import QdrantClient

        self.embedder = embedder or Embedder()
        self.collection = collection
        self.client = QdrantClient(url=url, timeout=60)

    def search(self, query: str, k: int = 5) -> list[Retrieved]:
        vec = self.embedder.embed_query(query)
        hits = self.client.query_points(
            collection_name=self.collection,
            query=vec,
            limit=k,
            with_payload=True,
        ).points
        return [
            Retrieved(chunk=Chunk.model_validate(h.payload), score=float(h.score), source="dense")
            for h in hits
        ]
