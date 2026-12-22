"""One shared Qdrant client per location.

Server mode (http URL) and embedded mode (a local directory) behind one call.
Embedded mode locks its storage folder, so a process must reuse a single client
per path — hence the cache: dense and hybrid retrievers share one client.
"""

from __future__ import annotations

import atexit
from functools import lru_cache


def is_server_url(location: str) -> bool:
    return location.startswith(("http://", "https://"))


@lru_cache(maxsize=None)
def get_client(location: str):
    from qdrant_client import QdrantClient

    if is_server_url(location):
        # Generous timeout: the first embed+upsert can run while the box is busy
        # (model downloads, cold caches); a short default trips too easily.
        return QdrantClient(url=location, timeout=120)
    client = QdrantClient(path=location)
    # Close (and flush) embedded storage while the interpreter is still intact;
    # left to __del__ at shutdown, it raises a noisy ImportError.
    atexit.register(client.close)
    return client
