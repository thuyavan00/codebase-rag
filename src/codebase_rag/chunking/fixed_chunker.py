"""Fixed-size (line-window) chunking — the naive baseline.

This is deliberately dumb: slide a fixed window of lines over the file with some
overlap, ignoring syntax entirely. It's the control the AST chunker is measured
against — it will happily cut a function in half and produce chunks with no symbol
name, which is exactly the failure mode the eval is designed to expose.
"""

from __future__ import annotations

from pathlib import Path

from codebase_rag.chunking.models import Chunk

WINDOW_LINES = 40
OVERLAP_LINES = 10


def chunk_source_fixed(
    source: str,
    file_path: str,
    language: str = "python",
    *,
    window: int = WINDOW_LINES,
    overlap: int = OVERLAP_LINES,
) -> list[Chunk]:
    lines = source.split("\n")
    step = max(1, window - overlap)
    chunks: list[Chunk] = []
    for start in range(0, len(lines), step):
        window_lines = lines[start : start + window]
        if not any(line.strip() for line in window_lines):
            continue
        text = "\n".join(window_lines)
        start_line = start + 1
        end_line = start + len(window_lines)
        chunks.append(
            Chunk(
                chunk_id=Chunk.make_id(file_path, start_line, end_line, text),
                text=text,
                file_path=file_path,
                language=language,
                kind="other",  # no syntactic identity — that's the point
                symbol=None,
                start_line=start_line,
                end_line=end_line,
            )
        )
        if start + window >= len(lines):
            break
    return chunks


def chunk_file_fixed(
    path: str | Path, *, repo_root: str | Path, language: str = "python"
) -> list[Chunk]:
    path = Path(path)
    rel = str(path.relative_to(repo_root))
    source = path.read_text(encoding="utf-8", errors="replace")
    return chunk_source_fixed(source, file_path=rel, language=language)
