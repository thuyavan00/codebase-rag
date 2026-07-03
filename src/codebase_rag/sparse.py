"""BM25 sparse retrieval over chunks, with code-aware tokenization.

Dense embeddings blur exact identifiers — ask "what calls `full_dispatch_request`"
and the vector model returns semantically-related code, not necessarily the caller.
BM25 over identifier tokens nails that case. Tokenization splits snake_case and
camelCase into parts *and* keeps the whole identifier, so both "full_dispatch_request"
and "dispatch" match.
"""

from __future__ import annotations

import re

from codebase_rag.chunking import Chunk
from codebase_rag.retrieve import Retrieved

_WORD = re.compile(r"[A-Za-z0-9_]+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z0-9]+|[A-Z]+|[0-9]+")


def tokenize_code(text: str) -> list[str]:
    """Lowercase tokens: each identifier plus its snake/camel sub-parts."""
    tokens: list[str] = []
    for word in _WORD.findall(text):
        lower = word.lower()
        tokens.append(lower)
        parts = [p for chunk in word.split("_") for p in _CAMEL.findall(chunk)]
        # Only add sub-parts when they actually decompose the identifier further.
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts)
    return tokens


class BM25Retriever:
    """Okapi BM25 over the chunk corpus, in-process."""

    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self._tokenized = [tokenize_code(chunk_index_text(c)) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized)

    def search(self, query: str, k: int = 5) -> list[Retrieved]:
        scores = self._bm25.get_scores(tokenize_code(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        for i in ranked[:k]:
            if scores[i] <= 0:
                break  # no term overlap beyond here
            results.append(
                Retrieved(chunk=self.chunks[i], score=float(scores[i]), source="bm25")
            )
        return results


def chunk_index_text(chunk: Chunk) -> str:
    """Text BM25 indexes for a chunk: symbol and path weighted in by repetition."""
    parts = [chunk.text, chunk.file_path]
    if chunk.symbol:
        # Repeat the symbol so exact-name queries score it strongly.
        parts += [chunk.symbol, chunk.symbol]
    return "\n".join(parts)
