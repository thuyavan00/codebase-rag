"""FastAPI service exposing the RAG pipeline, plus a minimal single-page UI.

Models and the retriever are built once at startup (they're expensive to load),
then reused across requests. The default retriever is the best-measured config
(AST + hybrid); override per request with the `config` field.

Run:  uvicorn codebase_rag.api:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from codebase_rag.config import OLLAMA_MODEL
from codebase_rag.retrievers import CONFIG_LABELS, build_retriever

# Cache of built retrievers by config name (each is costly to construct).
_retrievers: dict[str, object] = {}


def _get_retriever(config: str):
    if config not in _retrievers:
        _retrievers[config] = build_retriever(config)
    return _retrievers[config]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the default retriever so the first request isn't slow.
    _get_retriever("hybrid")
    yield
    _retrievers.clear()


app = FastAPI(title="Codebase RAG", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str
    k: int = 5
    config: str = "hybrid"


class AskRequest(BaseModel):
    question: str
    k: int = 5
    config: str = "hybrid"
    model: str = OLLAMA_MODEL


class SourceOut(BaseModel):
    citation: str
    file_path: str
    symbol: str | None
    start_line: int
    end_line: int
    score: float
    text: str


def _to_source(r) -> SourceOut:
    return SourceOut(
        citation=r.citation,
        file_path=r.chunk.file_path,
        symbol=r.chunk.symbol,
        start_line=r.chunk.start_line,
        end_line=r.chunk.end_line,
        score=round(r.score, 4),
        text=r.chunk.text,
    )


@app.get("/api/configs")
def configs() -> dict:
    return {"configs": list(CONFIG_LABELS), "labels": CONFIG_LABELS}


@app.post("/api/search")
def search(req: SearchRequest) -> dict:
    results = _get_retriever(req.config).search(req.query, k=req.k)
    return {"query": req.query, "config": req.config, "sources": [_to_source(r) for r in results]}


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    from codebase_rag.generate import generate_answer

    results = _get_retriever(req.config).search(req.question, k=req.k)
    answer = generate_answer(req.question, results, model=req.model)
    return {
        "question": req.question,
        "config": req.config,
        "answer": answer.text,
        "model": answer.model,
        "sources": [_to_source(r) for r in results],
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
