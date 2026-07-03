"""Build and validate the eval set from authored symbol references.

Resolves every (file, symbol) to a concrete line span using the ingested chunks,
verifies the corpus is at the pinned commit, checks id uniqueness, and writes the
pinned JSON. Any unresolved symbol aborts the build — the eval set is never
allowed to reference a location that doesn't exist.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from codebase_rag.chunking import Chunk
from codebase_rag.config import FLASK_COMMIT, FLASK_DIR, FLASK_EVALSET_PATH
from codebase_rag.eval.flask_questions import RAW_QUESTIONS
from codebase_rag.eval.resolve import resolve_symbol
from codebase_rag.eval.schema import EvalQuestion, EvalSet


def _corpus_commit(repo_dir: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def build_evalset(chunks: list[Chunk], *, commit: str = FLASK_COMMIT) -> EvalSet:
    seen_ids: set[str] = set()
    questions: list[EvalQuestion] = []
    for qid, qtype, text, gold_refs, note in RAW_QUESTIONS:
        if qid in seen_ids:
            raise ValueError(f"Duplicate question id: {qid}")
        seen_ids.add(qid)
        gold = [resolve_symbol(chunks, file, symbol) for file, symbol in gold_refs]
        questions.append(
            EvalQuestion(id=qid, question=text, type=qtype, gold=gold, note=note)
        )
    return EvalSet(repo="pallets/flask", commit=commit, questions=questions)


def build_and_write(chunks: list[Chunk], out_path: Path = FLASK_EVALSET_PATH) -> EvalSet:
    actual = _corpus_commit(FLASK_DIR)
    if actual and actual != FLASK_COMMIT:
        raise ValueError(
            f"Corpus at {FLASK_DIR} is at {actual[:12]} but eval set pins "
            f"{FLASK_COMMIT[:12]}. Re-checkout the pinned commit before building."
        )
    evalset = build_evalset(chunks)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(evalset.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
    return evalset
