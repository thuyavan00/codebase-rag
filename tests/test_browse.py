from pathlib import Path

import pytest

from codebase_rag import browse
from codebase_rag.chunking import Chunk


def _chunk(path, start, end, symbol=None, kind="function", part=None, part_of=None):
    return Chunk(
        chunk_id=f"{path}:{start}", text="x", file_path=path, language="python",
        kind=kind, symbol=symbol, start_line=start, end_line=end, part=part, part_of=part_of,
    )


def test_file_index_outline_sorted_and_split_symbols_merged():
    chunks = [
        _chunk("src/b.py", 1, 5, kind="module"),
        _chunk("src/a.py", 40, 60, "big", part=1, part_of=2),
        _chunk("src/a.py", 10, 39, "big", part=0, part_of=2),
        _chunk("src/a.py", 1, 8, "small"),
    ]
    files = browse.file_index(chunks)
    assert [f["path"] for f in files] == ["src/a.py", "src/b.py"]
    assert files[0]["symbols"] == [
        {"symbol": "small", "kind": "function", "start": 1, "end": 8},
        {"symbol": "big", "kind": "function", "start": 10, "end": 60},
    ]
    assert files[1]["symbols"] == []  # module glue has no symbol


def test_read_source_only_serves_indexed_files(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("print(1)\n")
    (tmp_path / "secret.env").write_text("KEY=1\n")
    allowed = frozenset({"src/a.py"})
    assert browse.read_source(tmp_path, "src/a.py", allowed) == "print(1)\n"
    for bad in ("secret.env", "../etc/passwd", "src/../secret.env", "/etc/passwd"):
        with pytest.raises(browse.SourceNotFound):
            browse.read_source(tmp_path, bad, allowed)


def test_highlight_lines_one_balanced_line_per_source_line():
    src = 'def f():\n    """multi\n    line"""\n    return 1\n'
    lines = browse.highlight_lines(src, "python")
    assert len(lines) == 4
    for line in lines:
        assert line.count("<span") == line.count("</span>")
    assert "multi" in lines[1] and "line" in lines[2]


def test_highlight_css_is_scoped():
    css = browse.highlight_css()
    assert ".hl .k" in css
    assert all(line.startswith(".hl") for line in css.splitlines())
