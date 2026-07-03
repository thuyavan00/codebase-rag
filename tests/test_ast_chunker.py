"""Tests for AST-aware chunking — the core differentiator, so guard it well."""

from __future__ import annotations

import textwrap

import pytest

from codebase_rag.chunking import chunk_source
from codebase_rag.chunking import ast_chunker

SAMPLE = textwrap.dedent(
    '''\
    """Module docstring."""
    import os
    from typing import Any

    CONST = 1


    def top_level(x: int) -> int:
        """A top-level function."""
        return x + 1


    @decorator
    def decorated(y):
        return y


    class Widget(Base):
        """A widget.

        With class-level config.
        """

        color = "red"
        size = 10

        def __init__(self, name):
            self.name = name

        @property
        def label(self) -> str:
            return self.name
    '''
)


@pytest.fixture
def chunks():
    return chunk_source(SAMPLE, file_path="sample.py")


def _by_symbol(chunks):
    return {c.symbol: c for c in chunks if c.symbol}


def test_functions_are_intact_with_correct_symbol(chunks):
    fn = _by_symbol(chunks)["top_level"]
    assert fn.kind == "function"
    assert "def top_level" in fn.text
    assert "return x + 1" in fn.text
    assert fn.parent_symbol is None


def test_decorators_are_included_in_the_chunk(chunks):
    fn = _by_symbol(chunks)["decorated"]
    assert fn.text.startswith("@decorator")
    assert "def decorated" in fn.text


def test_methods_get_qualified_symbols_and_parent(chunks):
    init = _by_symbol(chunks)["Widget.__init__"]
    assert init.kind == "method"
    assert init.parent_symbol == "Widget"
    assert "self.name = name" in init.text


def test_decorated_method_keeps_decorator(chunks):
    label = _by_symbol(chunks)["Widget.label"]
    assert "@property" in label.text
    assert "def label" in label.text


def test_class_header_captures_docstring_and_attributes(chunks):
    header = _by_symbol(chunks)["Widget"]
    assert header.kind == "class"
    assert "With class-level config." in header.text  # docstring retained
    assert 'color = "red"' in header.text  # class attribute retained
    assert "def __init__" not in header.text  # method bodies excluded


def test_module_preamble_is_captured(chunks):
    module_chunks = [c for c in chunks if c.kind == "module"]
    joined = "\n".join(c.text for c in module_chunks)
    assert "import os" in joined
    assert "CONST = 1" in joined


def test_line_ranges_match_source_exactly(chunks):
    src_lines = SAMPLE.splitlines()
    for c in chunks:
        lines = src_lines[c.start_line - 1 : c.end_line]
        if lines and not c.part:  # first/unsplit chunk starts at a token, not col 0
            lines[0] = lines[0].lstrip()
        assert c.text.rstrip() == "\n".join(lines).rstrip(), c.symbol or c.kind


def test_oversized_function_splits_into_contiguous_parts(monkeypatch):
    monkeypatch.setattr(ast_chunker, "MAX_CHUNK_CHARS", 80)
    body = "\n".join(f"    x{i} = {i}" for i in range(40))
    source = f"def big():\n{body}\n"
    chunks = chunk_source(source, file_path="big.py")
    parts = [c for c in chunks if c.symbol == "big"]
    assert len(parts) > 1
    assert all(c.part_of == len(parts) for c in parts)
    parts.sort(key=lambda c: c.part)
    for a, b in zip(parts, parts[1:]):
        assert a.end_line + 1 == b.start_line  # contiguous, no gaps or overlap


def test_chunk_ids_are_unique(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_fixed_chunker_windows_and_ignores_syntax():
    from codebase_rag.chunking.fixed_chunker import chunk_source_fixed

    source = "\n".join(f"line{i}" for i in range(100))
    chunks = chunk_source_fixed(source, "f.py", window=40, overlap=10)
    assert len(chunks) > 1
    assert all(c.symbol is None for c in chunks)  # no syntactic identity
    # Windows advance by (window - overlap) and cover the file.
    assert chunks[0].start_line == 1
    assert chunks[1].start_line == 31  # 40 - 10 + 1
