"""Retrieval evaluation harness.

Runs a retriever over the eval set and reports recall. Two metrics:
  * hit@k        — fraction of questions with >=1 gold span in the top-k. This is
                   the headline "did the correct chunk make the cut" number.
  * span_recall@k— mean over questions of (gold spans found / gold spans total),
                   which rewards finding *all* locations for multi-answer
                   (e.g. cross-reference) questions.

Everything is computed from a single top-max(ks) retrieval per question, sliced
per k, so swapping retrievers/configs is cheap and comparable.
"""

from __future__ import annotations

from collections import defaultdict

from pydantic import BaseModel

from codebase_rag.eval.schema import EvalQuestion, EvalSet
from codebase_rag.retrieve import Retriever


class QuestionResult(BaseModel):
    id: str
    type: str
    n_gold: int
    # For each rank (0-based) in the retrieved list, how many gold spans it hit
    # (overlap) / fully contained (containment).
    gold_hits_by_rank: list[int]
    gold_contained_by_rank: list[int]
    first_hit_rank: int | None  # 1-based rank of first chunk overlapping any gold


class EvalReport(BaseModel):
    config: str
    ks: list[int]
    n_questions: int
    # Overlap-based recall (lenient: chunk touches the answer range) — the brief's recall@k.
    hit_at_k: dict[int, float]
    span_recall_at_k: dict[int, float]
    # Containment-based recall (strict: one chunk fully holds the answer) — chunk quality.
    contain_at_k: dict[int, float]
    hit_at_k_by_type: dict[str, dict[int, float]]
    per_question: list[QuestionResult]

    def summary_rows(self) -> list[tuple[str, str]]:
        rows = [(f"hit@{k}", f"{self.hit_at_k[k]:.1%}") for k in self.ks]
        rows += [(f"contain@{k}", f"{self.contain_at_k[k]:.1%}") for k in self.ks]
        rows += [(f"span_recall@{k}", f"{self.span_recall_at_k[k]:.1%}") for k in self.ks]
        return rows


def _unique_gold_hits_in_top_k(q: EvalQuestion, retrieved_chunks, k: int) -> int:
    """Count distinct gold spans hit by any of the top-k chunks."""
    found = set()
    for rank, c in enumerate(retrieved_chunks[:k]):
        for gi, g in enumerate(q.gold):
            if g.overlaps(c.file_path, c.start_line, c.end_line):
                found.add(gi)
    return len(found)


def run_eval(
    eval_set: EvalSet,
    retriever: Retriever,
    *,
    config: str,
    ks: list[int] | None = None,
) -> EvalReport:
    ks = sorted(ks or [1, 3, 5, 10])
    max_k = ks[-1]

    per_question: list[QuestionResult] = []
    # Cache the retrieved chunk spans per question for span-recall computation.
    retrieved_by_q: dict[str, list] = {}
    for q in eval_set.questions:
        retrieved = retriever.search(q.question, k=max_k)
        retrieved_by_q[q.id] = [r.chunk for r in retrieved]
        # Reuse the same retrieval for the per-rank result.
        gold_hits_by_rank: list[int] = []
        gold_contained_by_rank: list[int] = []
        first_hit_rank: int | None = None
        for rank, c in enumerate(retrieved_by_q[q.id]):
            hits = sum(
                1 for g in q.gold if g.overlaps(c.file_path, c.start_line, c.end_line)
            )
            contained = sum(
                1 for g in q.gold if g.contained_in(c.file_path, c.start_line, c.end_line)
            )
            gold_hits_by_rank.append(hits)
            gold_contained_by_rank.append(contained)
            if hits and first_hit_rank is None:
                first_hit_rank = rank + 1
        per_question.append(
            QuestionResult(
                id=q.id,
                type=q.type,
                n_gold=len(q.gold),
                gold_hits_by_rank=gold_hits_by_rank,
                gold_contained_by_rank=gold_contained_by_rank,
                first_hit_rank=first_hit_rank,
            )
        )

    hit_at_k: dict[int, float] = {}
    contain_at_k: dict[int, float] = {}
    span_recall_at_k: dict[int, float] = {}
    by_type_hits: dict[str, dict[int, list[bool]]] = defaultdict(
        lambda: defaultdict(list)
    )

    q_by_id = {q.id: q for q in eval_set.questions}
    for k in ks:
        hits = []
        contains = []
        span_recalls = []
        for qr in per_question:
            q = q_by_id[qr.id]
            hits.append(any(h > 0 for h in qr.gold_hits_by_rank[:k]))
            contains.append(any(c > 0 for c in qr.gold_contained_by_rank[:k]))
            n_found = _unique_gold_hits_in_top_k(q, retrieved_by_q[q.id], k)
            span_recalls.append(n_found / qr.n_gold)
            by_type_hits[qr.type][k].append(hits[-1])
        hit_at_k[k] = sum(hits) / len(hits) if hits else 0.0
        contain_at_k[k] = sum(contains) / len(contains) if contains else 0.0
        span_recall_at_k[k] = sum(span_recalls) / len(span_recalls) if span_recalls else 0.0

    hit_at_k_by_type = {
        t: {k: (sum(v) / len(v) if v else 0.0) for k, v in ks_map.items()}
        for t, ks_map in by_type_hits.items()
    }

    return EvalReport(
        config=config,
        ks=ks,
        n_questions=len(eval_set.questions),
        hit_at_k=hit_at_k,
        span_recall_at_k=span_recall_at_k,
        contain_at_k=contain_at_k,
        hit_at_k_by_type=hit_at_k_by_type,
        per_question=per_question,
    )
