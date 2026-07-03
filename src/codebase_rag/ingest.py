"""Corpus ingestion: walk a repo, chunk every supported source file.

Writes chunks to JSONL — one self-describing chunk per line — which every later
stage (indexing, eval, inspection) reads back without needing the corpus present.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from codebase_rag.chunking import Chunk, chunk_file
from codebase_rag.chunking.fixed_chunker import chunk_file_fixed
from codebase_rag.config import LANGUAGE_BY_EXT

# Directories that add noise or bulk without helping library-code Q&A. The eval
# set targets Flask's own implementation, so tests/docs/examples are excluded by
# default; pass a different set to widen the corpus.
DEFAULT_EXCLUDE_DIRS = frozenset(
    {".git", "__pycache__", "docs", "examples", "tests", ".tox", ".venv", "build", "dist"}
)


def iter_source_files(
    repo_root: Path, exclude_dirs: frozenset[str] = DEFAULT_EXCLUDE_DIRS
) -> Iterator[Path]:
    """Yield supported source files under repo_root, skipping excluded dirs."""
    for path in sorted(repo_root.rglob("*")):
        if path.suffix not in LANGUAGE_BY_EXT or not path.is_file():
            continue
        if any(part in exclude_dirs for part in path.relative_to(repo_root).parts):
            continue
        yield path


def ingest_repo(
    repo_root: Path,
    exclude_dirs: frozenset[str] = DEFAULT_EXCLUDE_DIRS,
    strategy: str = "ast",
) -> Iterator[Chunk]:
    """Chunk every supported file under repo_root using the given strategy."""
    chunker = chunk_file if strategy == "ast" else chunk_file_fixed
    for path in iter_source_files(repo_root, exclude_dirs):
        language = LANGUAGE_BY_EXT[path.suffix]
        yield from chunker(path, repo_root=repo_root, language=language)


def write_chunks(chunks: Iterator[Chunk], out_path: Path) -> int:
    """Write chunks to JSONL, returning the count."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json(exclude_none=True))
            f.write("\n")
            n += 1
    return n


def read_chunks(path: Path) -> list[Chunk]:
    """Read chunks back from JSONL."""
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]
