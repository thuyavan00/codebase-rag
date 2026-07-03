"""The Chunk model — the unit of retrieval.

Every chunk carries enough metadata to (a) cite an exact source location in an
answer and (b) be scored by the eval harness against known-correct locations.
"""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, Field

ChunkKind = Literal["function", "method", "class", "module", "import", "other"]


class Chunk(BaseModel):
    """A single retrievable unit of code with its provenance.

    Line numbers are 1-based and inclusive on both ends, matching how editors and
    the eval set refer to source ranges.
    """

    chunk_id: str = Field(description="Stable content+location hash; used as the vector-store ID.")
    text: str = Field(description="The raw source text of the chunk.")

    # Provenance / metadata.
    file_path: str = Field(description="Repo-relative path, e.g. 'src/flask/app.py'.")
    language: str = Field(description="tree-sitter language name, e.g. 'python'.")
    kind: ChunkKind = Field(description="What syntactic construct this chunk represents.")
    symbol: str | None = Field(
        default=None, description="Qualified symbol name, e.g. 'Flask.dispatch_request'."
    )
    start_line: int = Field(description="1-based inclusive start line.")
    end_line: int = Field(description="1-based inclusive end line.")

    # Enclosing scope, for cross-reference/context questions.
    parent_symbol: str | None = Field(
        default=None, description="Enclosing class/function symbol, if any."
    )

    # Set when a large construct is split across multiple chunks.
    part: int | None = Field(default=None, description="0-based part index within a split symbol.")
    part_of: int | None = Field(default=None, description="Total number of parts for the symbol.")

    @property
    def n_lines(self) -> int:
        return self.end_line - self.start_line + 1

    @staticmethod
    def make_id(file_path: str, start_line: int, end_line: int, text: str) -> str:
        h = hashlib.sha1(f"{file_path}:{start_line}-{end_line}:{text}".encode()).hexdigest()
        return h[:16]
