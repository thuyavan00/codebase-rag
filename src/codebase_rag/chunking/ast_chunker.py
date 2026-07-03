"""AST-aware chunking with tree-sitter.

Why not fixed-size chunking? Slicing code every N characters cuts functions in
half: a chunk that starts mid-body has no signature, no docstring, and no symbol
name, so it matches poorly on both dense ("what does login do") and sparse
("find `authenticate_user`") queries. Here we walk the Python syntax tree and cut
only on real boundaries — whole functions, whole methods, whole classes — and
attach the symbol name and line range to each piece.

Strategy (Python):
  * Top-level `def`  -> one `function` chunk (decorators included).
  * Top-level `class`-> one `class` chunk for the header/docstring/class-vars,
                        plus one `method` chunk per method (symbol = Class.method).
  * Everything else at module level (imports, constants, module docstring,
    `if __name__` blocks) -> coalesced into `module` chunks.
  * A construct larger than MAX_CHUNK_CHARS is split at line boundaries into
    numbered parts (part / part_of) so it stays citable. This is the one place we
    fall back from "semantic unit" to "windowed" — logged via metadata, not silent.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from tree_sitter import Language, Node, Parser

from codebase_rag.chunking.models import Chunk, ChunkKind

# Chars, not tokens: a coarse but model-agnostic cap, sized to the dense
# embedding model's context window so chunks are never silently truncated at
# embed time. The MVP model is jinaai/jina-embeddings-v2-base-code (8192-token
# context); ~4000 chars is roughly 1000 tokens — safely inside that window while
# still keeping the embedding focused. At this cap only a handful of Flask's
# largest methods split; almost every function stays intact (differentiator #1).
MAX_CHUNK_CHARS = 4000


@lru_cache(maxsize=None)
def _parser(language: str) -> Parser:
    if language != "python":
        raise ValueError(f"Unsupported language: {language!r} (only 'python' so far)")
    import tree_sitter_python

    return Parser(Language(tree_sitter_python.language()))


def _text(node: Node, src: bytes) -> str:
    return src[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _lines(node: Node) -> tuple[int, int]:
    """1-based inclusive (start, end) line range."""
    return node.start_point[0] + 1, node.end_point[0] + 1


def _name(node: Node) -> str | None:
    ident = node.child_by_field_name("name")
    return ident.text.decode() if ident is not None else None


def _window_by_lines(text: str) -> list[tuple[int, str]]:
    """Split text into (line_offset, part_text) windows, each <= MAX_CHUNK_CHARS.

    Cuts only at newline boundaries, never mid-line. line_offset is 0-based from
    the start of `text`. Used as the fallback when a semantic unit is too big.
    """
    src_lines = text.split("\n")
    parts: list[tuple[int, str]] = []
    cur: list[str] = []
    cur_start = 0
    size = 0
    for i, line in enumerate(src_lines):
        if size + len(line) + 1 > MAX_CHUNK_CHARS and cur:
            parts.append((cur_start, "\n".join(cur)))
            cur, cur_start, size = [], i, 0
        cur.append(line)
        size += len(line) + 1
    if cur:
        parts.append((cur_start, "\n".join(cur)))
    return parts


def _build_chunks(
    text: str,
    *,
    file_path: str,
    language: str,
    kind: ChunkKind,
    symbol: str | None,
    parent_symbol: str | None,
    start_line: int,
    end_line: int,
) -> list[Chunk]:
    """One chunk if `text` fits the cap, else numbered parts split at line boundaries."""
    if len(text) <= MAX_CHUNK_CHARS:
        return [
            Chunk(
                chunk_id=Chunk.make_id(file_path, start_line, end_line, text),
                text=text,
                file_path=file_path,
                language=language,
                kind=kind,
                symbol=symbol,
                start_line=start_line,
                end_line=end_line,
                parent_symbol=parent_symbol,
            )
        ]
    parts = _window_by_lines(text)
    chunks: list[Chunk] = []
    for idx, (offset, ptext) in enumerate(parts):
        p_start = start_line + offset
        p_end = p_start + ptext.count("\n")
        chunks.append(
            Chunk(
                chunk_id=Chunk.make_id(file_path, p_start, p_end, ptext),
                text=ptext,
                file_path=file_path,
                language=language,
                kind=kind,
                symbol=symbol,
                start_line=p_start,
                end_line=p_end,
                parent_symbol=parent_symbol,
                part=idx,
                part_of=len(parts),
            )
        )
    return chunks


def _definition(node: Node) -> Node:
    """Unwrap a `decorated_definition` to the inner class/function definition."""
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition")
        if inner is not None:
            return inner
    return node


def _emit(
    node: Node,
    src: bytes,
    *,
    file_path: str,
    language: str,
    kind: ChunkKind,
    symbol: str | None,
    parent_symbol: str | None,
) -> list[Chunk]:
    """Turn one AST node into one chunk, or several numbered parts if oversized."""
    start, end = _lines(node)
    return _build_chunks(
        _text(node, src),
        file_path=file_path,
        language=language,
        kind=kind,
        symbol=symbol,
        parent_symbol=parent_symbol,
        start_line=start,
        end_line=end,
    )


def _chunk_class(node: Node, src: bytes, *, file_path: str, language: str) -> list[Chunk]:
    """A class -> a header chunk + one chunk per method (recursing nested classes)."""
    defn = _definition(node)
    class_name = _name(defn)
    body = defn.child_by_field_name("body")
    if body is None:
        return _emit(
            node, src, file_path=file_path, language=language,
            kind="class", symbol=class_name, parent_symbol=None,
        )

    chunks: list[Chunk] = []
    # Header = the class signature, docstring, and class-level attributes — i.e.
    # everything up to the first method — so "where is class X" and its config
    # attributes stay retrievable without duplicating every method body. We stop
    # at the first def rather than at body.start (which would drop the docstring).
    first_def = next(
        (
            child
            for child in body.named_children
            if _definition(child).type in ("function_definition", "class_definition")
        ),
        None,
    )
    header_end_byte = first_def.start_byte if first_def is not None else node.end_byte
    header_text = src[node.start_byte : header_end_byte].decode("utf-8", errors="replace").rstrip()
    header_start = node.start_point[0] + 1
    if header_text.strip():
        chunks += _build_chunks(
            header_text,
            file_path=file_path,
            language=language,
            kind="class",
            symbol=class_name,
            parent_symbol=None,
            start_line=header_start,
            end_line=header_start + header_text.count("\n"),
        )

    for child in body.named_children:
        inner = _definition(child)
        if inner.type == "function_definition":
            method = _name(inner)
            symbol = f"{class_name}.{method}" if class_name and method else method
            chunks += _emit(
                child, src, file_path=file_path, language=language,
                kind="method", symbol=symbol, parent_symbol=class_name,
            )
        elif inner.type == "class_definition":
            chunks += _chunk_class(child, src, file_path=file_path, language=language)
        # Class-level statements (attributes, docstring) are already covered by the
        # header chunk above, so we don't emit them again here.
    return chunks


def _flush_module(
    nodes: list[Node], src: bytes, *, file_path: str, language: str
) -> list[Chunk]:
    """Coalesce a run of top-level non-def statements into module chunk(s)."""
    if not nodes:
        return []
    start_byte = nodes[0].start_byte
    end_byte = nodes[-1].end_byte
    text = src[start_byte:end_byte].decode("utf-8", errors="replace")
    if not text.strip():
        return []
    start = nodes[0].start_point[0] + 1
    end = nodes[-1].end_point[0] + 1
    return _build_chunks(
        text,
        file_path=file_path,
        language=language,
        kind="module",
        symbol=None,
        parent_symbol=None,
        start_line=start,
        end_line=end,
    )


def chunk_source(source: str, file_path: str, language: str = "python") -> list[Chunk]:
    """Chunk one source string into AST-aware chunks."""
    src = source.encode("utf-8")
    tree = _parser(language).parse(src)
    root = tree.root_node

    chunks: list[Chunk] = []
    pending: list[Node] = []
    for node in root.named_children:
        inner = _definition(node)
        if inner.type == "function_definition":
            chunks += _flush_module(pending, src, file_path=file_path, language=language)
            pending = []
            chunks += _emit(
                node, src, file_path=file_path, language=language,
                kind="function", symbol=_name(inner), parent_symbol=None,
            )
        elif inner.type == "class_definition":
            chunks += _flush_module(pending, src, file_path=file_path, language=language)
            pending = []
            chunks += _chunk_class(node, src, file_path=file_path, language=language)
        else:
            pending.append(node)
    chunks += _flush_module(pending, src, file_path=file_path, language=language)
    return chunks


def chunk_file(path: str | Path, *, repo_root: str | Path, language: str = "python") -> list[Chunk]:
    """Read a file and chunk it, recording its path relative to the repo root."""
    path = Path(path)
    rel = str(path.relative_to(repo_root))
    source = path.read_text(encoding="utf-8", errors="replace")
    return chunk_source(source, file_path=rel, language=language)
