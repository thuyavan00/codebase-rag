"""Dense embedding of chunks and queries.

Wraps a sentence-transformers model behind a tiny interface so the rest of the
pipeline never imports torch directly and the model is loaded lazily/once.
"""

from __future__ import annotations

from functools import lru_cache

from codebase_rag.chunking import Chunk
from codebase_rag.config import EMBED_MODEL


@lru_cache(maxsize=2)
def _model(name: str):
    # Imported lazily: torch is heavy and only needed for embedding-time work.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, trust_remote_code=False)


class Embedder:
    """Encodes text to L2-normalized vectors (so dot product == cosine similarity)."""

    def __init__(self, model_name: str = EMBED_MODEL):
        self.model_name = model_name
        self._m = _model(model_name)

    @property
    def dim(self) -> int:
        return self._m.get_sentence_embedding_dimension()

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        vecs = self._m.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 256,
            convert_to_numpy=True,
        )
        return vecs.tolist()

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]

    def embed_chunks(self, chunks: list[Chunk], batch_size: int = 32) -> list[list[float]]:
        return self.embed_texts([chunk_embedding_text(c) for c in chunks], batch_size=batch_size)


def chunk_embedding_text(chunk: Chunk) -> str:
    """The text we actually embed for a chunk.

    Prepending the file path and symbol gives the dense model a little of the
    signal BM25 gets for free (identifiers, module names), which measurably helps
    definition-style queries without hurting conceptual ones.
    """
    header = chunk.file_path
    if chunk.symbol:
        header += f" — {chunk.symbol}"
    return f"{header}\n\n{chunk.text}"
