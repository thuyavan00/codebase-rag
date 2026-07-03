"""Hybrid retrieval via Reciprocal Rank Fusion (RRF).

RRF combines rankings without needing to calibrate dense cosine scores against
BM25 scores (which live on totally different scales): a chunk's fused score is the
sum over retrievers of 1/(rrf_k + rank). Simple, robust, and the clean default the
brief calls for. Each base retriever is queried for `fetch_k` candidates so good
items ranked low by one retriever still survive fusion.
"""

from __future__ import annotations

from codebase_rag.retrieve import Retrieved, Retriever

RRF_K = 60  # standard constant; dampens the influence of exact rank position.


class HybridRetriever:
    def __init__(
        self,
        retrievers: list[Retriever],
        *,
        rrf_k: int = RRF_K,
        fetch_k: int = 30,
    ):
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.fetch_k = fetch_k

    def search(self, query: str, k: int = 5) -> list[Retrieved]:
        fused: dict[str, float] = {}
        chunk_by_id: dict[str, Retrieved] = {}
        for retriever in self.retrievers:
            for rank, r in enumerate(retriever.search(query, k=self.fetch_k)):
                cid = r.chunk.chunk_id
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                # Keep the first-seen Retrieved for its chunk payload.
                chunk_by_id.setdefault(cid, r)
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        out = []
        for cid, score in ranked[:k]:
            base = chunk_by_id[cid]
            out.append(Retrieved(chunk=base.chunk, score=score, source="hybrid"))
        return out
