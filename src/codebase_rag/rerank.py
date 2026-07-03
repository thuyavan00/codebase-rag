"""Cross-encoder reranking.

A bi-encoder (dense retrieval) embeds query and chunk separately, so it can't
model fine-grained interactions between them. A cross-encoder scores the (query,
chunk) pair jointly — far more precise, but too slow to run over the whole corpus.
So we use it as a *reranker*: pull a wide candidate set with the fast retriever(s),
then reorder just those with the cross-encoder.
"""

from __future__ import annotations

from functools import lru_cache

from codebase_rag.config import RERANK_MODEL
from codebase_rag.retrieve import Retrieved, Retriever


@lru_cache(maxsize=2)
def _cross_encoder(name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name)


class RerankingRetriever:
    """Wrap a base retriever: fetch `fetch_k` candidates, rerank, return top-k."""

    def __init__(
        self,
        base: Retriever,
        *,
        model_name: str = RERANK_MODEL,
        fetch_k: int = 30,
    ):
        self.base = base
        self.model_name = model_name
        self.fetch_k = fetch_k
        self._ce = _cross_encoder(model_name)

    def search(self, query: str, k: int = 5) -> list[Retrieved]:
        candidates = self.base.search(query, k=self.fetch_k)
        if not candidates:
            return []
        pairs = [(query, r.chunk.text) for r in candidates]
        scores = self._ce.predict(pairs)
        reranked = sorted(
            zip(candidates, scores), key=lambda cs: float(cs[1]), reverse=True
        )
        return [
            Retrieved(chunk=r.chunk, score=float(s), source="rerank")
            for r, s in reranked[:k]
        ]
