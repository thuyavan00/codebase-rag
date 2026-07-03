"""Resolve symbol references to concrete source spans.

Questions are authored against *symbols* ('src/flask/app.py', 'Flask.url_for'),
not raw line numbers — then resolved to line ranges from the ingested chunks. This
keeps the eval set correct by construction: a symbol either resolves to its real
span at the pinned commit or the build fails loudly. No hand-counted line numbers.
"""

from __future__ import annotations

from codebase_rag.chunking import Chunk
from codebase_rag.eval.schema import GoldSpan


class SymbolResolutionError(ValueError):
    pass


def resolve_symbol(chunks: list[Chunk], file: str, symbol: str) -> GoldSpan:
    """Map (file, symbol) to the span covering all of that symbol's chunk parts."""
    matches = [c for c in chunks if c.file_path == file and c.symbol == symbol]
    if not matches:
        raise SymbolResolutionError(f"No chunk for symbol {symbol!r} in {file}")
    return GoldSpan(
        file=file,
        start_line=min(c.start_line for c in matches),
        end_line=max(c.end_line for c in matches),
        symbol=symbol,
    )
