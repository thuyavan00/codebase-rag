"""Code browser support: the indexed file tree and syntax-highlighted source.

Only files that were actually ingested can be read, so the endpoint can never be
pointed at anything else on disk (no path traversal, no secrets): the allow-list
is the set of `file_path`s in the chunks. Kept free of web-framework imports so
the base-deps test suite covers it.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from codebase_rag.chunking import Chunk

# Dark theme matching the UI. Classes are scoped under .hl so they can't leak.
PYGMENTS_STYLE = "github-dark"


def file_index(chunks: list[Chunk]) -> list[dict]:
    """One entry per indexed file: path, language, and its symbol outline."""
    by_file: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_file.setdefault(c.file_path, []).append(c)
    files = []
    for path in sorted(by_file):
        cs = sorted(by_file[path], key=lambda c: c.start_line)
        symbols: list[dict] = []
        for c in cs:
            if not c.symbol:
                continue  # module-level glue has no symbol to list
            if c.part and symbols and symbols[-1]["symbol"] == c.symbol:
                # Later part of a split construct: extend the entry, don't repeat it.
                symbols[-1]["end"] = c.end_line
                continue
            symbols.append(
                {"symbol": c.symbol, "kind": c.kind, "start": c.start_line, "end": c.end_line}
            )
        files.append({"path": path, "language": cs[0].language, "symbols": symbols})
    return files


class SourceNotFound(LookupError):
    pass


def read_source(root: Path, path: str, allowed: frozenset[str]) -> str:
    """Return the text of an indexed file. Anything not indexed is 'not found'."""
    if path not in allowed:
        raise SourceNotFound(path)
    return _read(root, path)


@lru_cache(maxsize=64)
def _read(root: Path, path: str) -> str:
    return (root / path).read_text(encoding="utf-8", errors="replace")


@lru_cache(maxsize=64)
def highlight_lines(text: str, language: str) -> list[str]:
    """Syntax-highlight a file into one self-contained HTML string per line.

    Pygments closes and reopens token spans at line breaks, so each line is
    balanced HTML (a docstring spanning lines highlights correctly), and line
    i of the result is source line i+1.
    """
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import get_lexer_by_name

    lexer = get_lexer_by_name(language, stripnl=False, ensurenl=False)
    html = highlight(text, lexer, HtmlFormatter(nowrap=True))
    lines = html.split("\n")
    # A trailing newline would otherwise add a phantom empty last line.
    n_source = len(text.splitlines())
    return lines[:n_source]


@lru_cache(maxsize=1)
def highlight_css() -> str:
    from pygments.formatters import HtmlFormatter

    css = HtmlFormatter(style=PYGMENTS_STYLE).get_style_defs(".hl")
    # Pygments also emits a few global rules (pre, .linenos) we don't want.
    return "\n".join(line for line in css.splitlines() if line.startswith(".hl"))
