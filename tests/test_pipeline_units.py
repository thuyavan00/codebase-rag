"""Unit tests for retrieval/generation glue that doesn't need models or services."""

from __future__ import annotations

from codebase_rag.chunking import Chunk
from codebase_rag.embed import chunk_embedding_text
from codebase_rag.generate import build_prompt
from codebase_rag.index import _point_id
from codebase_rag.retrieve import Retrieved


def _chunk(**kw) -> Chunk:
    base = dict(
        chunk_id="abc123def4567890",
        text="def dispatch_request(self): ...",
        file_path="src/flask/app.py",
        language="python",
        kind="method",
        symbol="Flask.dispatch_request",
        start_line=879,
        end_line=902,
    )
    base.update(kw)
    return Chunk(**base)


def test_point_id_roundtrips_16_hex_chars():
    cid = "abc123def4567890"
    assert _point_id(cid) == int(cid, 16)
    assert _point_id(cid) < 2**64


def test_citation_includes_symbol_and_location():
    r = Retrieved(chunk=_chunk(), score=0.9, source="dense")
    assert r.citation == "Flask.dispatch_request (src/flask/app.py:879-902)"


def test_citation_without_symbol_is_just_location():
    r = Retrieved(chunk=_chunk(symbol=None, kind="module"), score=0.5, source="dense")
    assert r.citation == "src/flask/app.py:879-902"


def test_embedding_text_prepends_path_and_symbol():
    text = chunk_embedding_text(_chunk())
    assert text.startswith("src/flask/app.py — Flask.dispatch_request")
    assert "def dispatch_request" in text


def test_build_prompt_embeds_context_and_citations():
    r = Retrieved(chunk=_chunk(), score=0.9, source="dense")
    prompt = build_prompt("How does dispatch work?", [r])
    assert "How does dispatch work?" in prompt
    assert "src/flask/app.py:879-902" in prompt
    assert "def dispatch_request" in prompt
