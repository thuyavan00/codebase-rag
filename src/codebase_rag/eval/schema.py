"""Eval-set schema.

Each question pins its answer to one or more source spans in the target repo at
a specific commit, so line numbers stay valid. Retrieval is scored by whether a
retrieved chunk *overlaps* a gold span in the same file — overlap, not exact
match, because a correct answer may live anywhere inside a function we chunked.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

QuestionType = Literal["definition", "conceptual", "cross_reference", "behavioral"]


class GoldSpan(BaseModel):
    """A known-correct source location for an answer."""

    file: str = Field(description="Repo-relative path, e.g. 'src/flask/app.py'.")
    start_line: int
    end_line: int
    symbol: str | None = Field(default=None, description="For readability/validation.")

    def overlaps(self, file: str, start_line: int, end_line: int) -> bool:
        """Lenient: the chunk touches the answer's line range at all."""
        return (
            file == self.file
            and start_line <= self.end_line
            and end_line >= self.start_line
        )

    def contained_in(self, file: str, start_line: int, end_line: int) -> bool:
        """Strict: the chunk fully holds the answer span (whole-unit retrieval)."""
        return file == self.file and start_line <= self.start_line and end_line >= self.end_line


class EvalQuestion(BaseModel):
    id: str
    question: str
    type: QuestionType
    gold: list[GoldSpan] = Field(min_length=1, description="Correct source location(s).")
    note: str | None = Field(default=None, description="Optional rationale for graders.")


class EvalSet(BaseModel):
    """The versioned eval set. `commit` pins line numbers to a repo state."""

    repo: str
    commit: str
    questions: list[EvalQuestion]
