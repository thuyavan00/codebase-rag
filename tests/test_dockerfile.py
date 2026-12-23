"""The Dockerfile's index stage copies a hand-picked list of modules (so UI/API
edits don't invalidate the slow embedding step). Guard that list against drift:
it must contain everything ingest.py and index.py import from the package."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "codebase_rag"


def _module_file(name: str) -> Path:
    rel = Path(*name.split(".")[1:])
    pkg_init = PKG / rel / "__init__.py"
    return pkg_init if pkg_init.exists() else PKG / rel.with_suffix(".py")


def _import_closure(*roots: str) -> set[Path]:
    seen: set[Path] = set()
    todo = [_module_file(r) for r in roots]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("codebase_rag"):
                todo.append(_module_file(node.module))
                for alias in node.names:  # `from codebase_rag.chunking import models`
                    sub = _module_file(f"{node.module}.{alias.name}")
                    if sub.exists() and sub.suffix == ".py" and sub.stem == alias.name:
                        todo.append(sub)
    return seen | {PKG / "__init__.py"}


def _index_stage_copies() -> set[Path]:
    text = (ROOT / "Dockerfile").read_text()
    stage = text.split("AS index", 1)[1].split("\nFROM ", 1)[0]
    copied: set[Path] = set()
    for cmd in re.findall(r"^COPY (.+?)(?<!\\)$", stage, flags=re.M | re.S):
        args = [a for a in cmd.replace("\\\n", " ").split() if not a.startswith("--")][:-1]
        for a in args:
            p = ROOT / a
            copied |= set(p.rglob("*.py")) if p.is_dir() else {p}
    return copied


def test_index_stage_copies_the_full_import_closure():
    missing = _import_closure("codebase_rag.ingest", "codebase_rag.index") - _index_stage_copies()
    assert not missing, f"Dockerfile index stage is missing: {sorted(str(m.relative_to(ROOT)) for m in missing)}"
