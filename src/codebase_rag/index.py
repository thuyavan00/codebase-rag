"""Qdrant indexing: embed chunks and upsert them as vectors + payload.

The chunk's full metadata rides along as the point payload, so retrieval returns
everything needed to cite a source and score the eval — without touching the JSONL.
"""

from __future__ import annotations

from codebase_rag.chunking import Chunk
from codebase_rag.config import QDRANT_COLLECTION, QDRANT_URL
from codebase_rag.embed import Embedder


def _client(url: str):
    from qdrant_client import QdrantClient

    # Generous timeout: the first embed+upsert can run while the box is busy
    # (model downloads, cold caches); a short default trips too easily.
    return QdrantClient(url=url, timeout=120)


def _point_id(chunk_id: str) -> int:
    # Qdrant point IDs must be uint64 or UUID; our chunk_id is a 16-hex-char sha1
    # prefix, which fits in 64 bits.
    return int(chunk_id, 16)


def build_index(
    chunks: list[Chunk],
    *,
    embedder: Embedder | None = None,
    url: str = QDRANT_URL,
    collection: str = QDRANT_COLLECTION,
    batch_size: int = 64,
) -> int:
    """(Re)create the collection and upsert all chunk vectors. Returns count."""
    from qdrant_client import models

    embedder = embedder or Embedder()
    client = _client(url)

    client.recreate_collection(
        collection_name=collection,
        vectors_config=models.VectorParams(
            size=embedder.dim, distance=models.Distance.COSINE
        ),
    )

    vectors = embedder.embed_chunks(chunks, batch_size=batch_size)
    points = [
        models.PointStruct(
            id=_point_id(c.chunk_id),
            vector=vec,
            payload=c.model_dump(exclude_none=True),
        )
        for c, vec in zip(chunks, vectors)
    ]
    # Upsert in batches to keep request sizes sane.
    for i in range(0, len(points), 256):
        client.upsert(collection_name=collection, points=points[i : i + 256])
    return len(points)
