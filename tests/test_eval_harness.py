"""Tests for recall@k computation — the numbers that go in the README, so pin them."""

from __future__ import annotations

from codebase_rag.chunking import Chunk
from codebase_rag.eval.harness import run_eval
from codebase_rag.eval.schema import EvalQuestion, EvalSet, GoldSpan
from codebase_rag.retrieve import Retrieved


def _chunk(file, start, end, symbol="s"):
    return Chunk(
        chunk_id=f"{file}{start}",
        text="x",
        file_path=file,
        language="python",
        kind="function",
        symbol=symbol,
        start_line=start,
        end_line=end,
    )


class FakeRetriever:
    """Returns a fixed list of chunks (as Retrieved) regardless of query."""

    def __init__(self, chunks):
        self._chunks = chunks

    def search(self, query, k=5):
        return [
            Retrieved(chunk=c, score=1.0 - i * 0.1, source="dense")
            for i, c in enumerate(self._chunks[:k])
        ]


def _set(question):
    return EvalSet(repo="r", commit="c", questions=[question])


def test_hit_at_k_respects_rank():
    # Gold at a.py:10-20. Retriever returns it at rank 3 (index 2).
    q = EvalQuestion(
        id="q1", question="?", type="definition",
        gold=[GoldSpan(file="a.py", start_line=10, end_line=20)],
    )
    retriever = FakeRetriever(
        [_chunk("a.py", 100, 110), _chunk("b.py", 1, 5), _chunk("a.py", 12, 15)]
    )
    r = run_eval(_set(q), retriever, config="t", ks=[1, 2, 3])
    assert r.hit_at_k[1] == 0.0  # not in top-1
    assert r.hit_at_k[2] == 0.0  # not in top-2
    assert r.hit_at_k[3] == 1.0  # found at rank 3
    assert r.per_question[0].first_hit_rank == 3


def test_overlap_not_exact_match():
    # A retrieved chunk that merely overlaps the gold span counts as a hit.
    q = EvalQuestion(
        id="q1", question="?", type="definition",
        gold=[GoldSpan(file="a.py", start_line=10, end_line=20)],
    )
    retriever = FakeRetriever([_chunk("a.py", 18, 40)])  # overlaps 18-20
    r = run_eval(_set(q), retriever, config="t", ks=[1])
    assert r.hit_at_k[1] == 1.0


def test_span_recall_counts_distinct_gold_spans():
    # Two gold spans; retriever finds only one in top-2.
    q = EvalQuestion(
        id="q1", question="?", type="cross_reference",
        gold=[
            GoldSpan(file="a.py", start_line=10, end_line=20),
            GoldSpan(file="b.py", start_line=5, end_line=9),
        ],
    )
    retriever = FakeRetriever([_chunk("a.py", 11, 12), _chunk("c.py", 1, 2)])
    r = run_eval(_set(q), retriever, config="t", ks=[2])
    assert r.hit_at_k[2] == 1.0  # at least one gold found -> question is a hit
    assert r.span_recall_at_k[2] == 0.5  # 1 of 2 gold spans found


def test_wrong_file_is_not_a_hit():
    q = EvalQuestion(
        id="q1", question="?", type="definition",
        gold=[GoldSpan(file="a.py", start_line=10, end_line=20)],
    )
    retriever = FakeRetriever([_chunk("other.py", 10, 20)])  # same lines, wrong file
    r = run_eval(_set(q), retriever, config="t", ks=[1])
    assert r.hit_at_k[1] == 0.0


def test_by_type_breakdown():
    qs = [
        EvalQuestion(id="d1", question="?", type="definition",
                     gold=[GoldSpan(file="a.py", start_line=1, end_line=5)]),
        EvalQuestion(id="c1", question="?", type="conceptual",
                     gold=[GoldSpan(file="b.py", start_line=1, end_line=5)]),
    ]
    # Retriever only ever returns a.py -> definition hits, conceptual misses.
    retriever = FakeRetriever([_chunk("a.py", 1, 5)])
    r = run_eval(EvalSet(repo="r", commit="c", questions=qs), retriever, config="t", ks=[1])
    assert r.hit_at_k_by_type["definition"][1] == 1.0
    assert r.hit_at_k_by_type["conceptual"][1] == 0.0


def test_containment_is_stricter_than_overlap():
    # Chunk overlaps the gold but does NOT contain it fully.
    q = EvalQuestion(
        id="q1", question="?", type="definition",
        gold=[GoldSpan(file="a.py", start_line=10, end_line=30)],
    )
    retriever = FakeRetriever([_chunk("a.py", 25, 40)])  # overlaps 25-30, not contained
    r = run_eval(_set(q), retriever, config="t", ks=[1])
    assert r.hit_at_k[1] == 1.0       # overlap: yes
    assert r.contain_at_k[1] == 0.0   # containment: no

    # A chunk that fully contains the gold span counts for both.
    retriever2 = FakeRetriever([_chunk("a.py", 5, 40)])
    r2 = run_eval(_set(q), retriever2, config="t", ks=[1])
    assert r2.contain_at_k[1] == 1.0
