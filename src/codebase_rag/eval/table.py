"""Run the full config matrix and emit the README comparison table.

The matrix spans both axes the brief asks for: chunking strategy (fixed vs AST)
and retrieval (dense / BM25 / hybrid / +rerank). Reports two metrics per config —
overlap recall (the brief's recall@k) and containment recall (whole-unit
retrieval), because they tell different halves of the story.
"""

from __future__ import annotations

from codebase_rag.config import (
    CHUNKS_FIXED_PATH,
    CHUNKS_PATH,
    QDRANT_COLLECTION,
    QDRANT_COLLECTION_FIXED,
)
from codebase_rag.eval.harness import EvalReport, run_eval
from codebase_rag.eval.schema import EvalSet
from codebase_rag.ingest import read_chunks

# (label, retriever-config, uses-fixed-collection?)
MATRIX = [
    ("Fixed-size chunking, dense only", "dense", True),
    ("Fixed-size chunking, hybrid", "hybrid", True),
    ("AST chunking, dense only", "dense", False),
    ("AST chunking, BM25 only", "bm25", False),
    ("AST chunking, hybrid (dense+BM25)", "hybrid", False),
    ("AST chunking, hybrid + rerank", "rerank", False),
]


def run_matrix(evalset: EvalSet, ks: list[int] | None = None) -> list[EvalReport]:
    from codebase_rag.retrievers import build_retriever

    ks = ks or [1, 3, 5, 10]
    ast_chunks = read_chunks(CHUNKS_PATH)
    fixed_chunks = read_chunks(CHUNKS_FIXED_PATH) if CHUNKS_FIXED_PATH.exists() else None

    reports: list[EvalReport] = []
    for label, config, use_fixed in MATRIX:
        if use_fixed:
            if fixed_chunks is None:
                continue
            retriever = build_retriever(
                config, chunks=fixed_chunks, collection=QDRANT_COLLECTION_FIXED
            )
        else:
            retriever = build_retriever(config, chunks=ast_chunks, collection=QDRANT_COLLECTION)
        reports.append(run_eval(evalset, retriever, config=label, ks=ks))
    return reports


def to_markdown(reports: list[EvalReport], ks: list[int] | None = None) -> str:
    ks = ks or [1, 5, 10]
    header = ["Config"] + [f"recall@{k}" for k in ks] + [f"contain@{k}" for k in ks]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in reports:
        cells = (
            [r.config]
            + [f"{r.hit_at_k[k]:.1%}" for k in ks]
            + [f"{r.contain_at_k[k]:.1%}" for k in ks]
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
