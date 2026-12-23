"""FastAPI service exposing the RAG pipeline, plus a minimal single-page UI.

Models and the retriever are built once at startup (they're expensive to load),
then reused across requests. The default retriever is the best-measured config
(AST + hybrid); override per request with the `config` field.

Run:  uvicorn codebase_rag.api:app --reload
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from codebase_rag import browse
from codebase_rag.config import (
    API_CONFIGS,
    ASK_RATE_LIMIT_PER_HOUR,
    CHUNKS_PATH,
    FLASK_COMMIT,
    FLASK_DIR,
    TRUSTED_PROXY_HOPS,
)
from codebase_rag.ingest import read_chunks
from codebase_rag.netutil import client_ip
from codebase_rag.retrievers import CONFIG_LABELS, build_retriever

# Configs this deployment serves, in the canonical order.
SERVED_CONFIGS = [c for c in CONFIG_LABELS if c in API_CONFIGS]
DEFAULT_CONFIG = "hybrid" if "hybrid" in SERVED_CONFIGS else SERVED_CONFIGS[0]

# Cache of built retrievers by config name (each is costly to construct).
_retrievers: dict[str, object] = {}


def _get_retriever(config: str):
    if config not in SERVED_CONFIGS:
        raise HTTPException(400, f"Unknown or disabled config {config!r}; use one of {SERVED_CONFIGS}")
    if config not in _retrievers:
        _retrievers[config] = build_retriever(config)
    return _retrievers[config]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the default retriever so the first request isn't slow.
    _get_retriever(DEFAULT_CONFIG)
    yield
    _retrievers.clear()


app = FastAPI(title="Codebase RAG", lifespan=lifespan)


# Per-IP timestamps of recent /api/ask calls (in-memory; fine for one replica).
_ask_log: dict[str, deque[float]] = defaultdict(deque)


def _check_rate_limit(request: Request) -> None:
    if ASK_RATE_LIMIT_PER_HOUR <= 0:
        return
    ip = client_ip(
        request.headers.get("x-forwarded-for", ""),
        request.client.host if request.client else "?",
        TRUSTED_PROXY_HOPS,
    )
    now = time.monotonic()
    log = _ask_log[ip]
    while log and now - log[0] > 3600:
        log.popleft()
    if len(log) >= ASK_RATE_LIMIT_PER_HOUR:
        raise HTTPException(429, "Rate limit reached for this demo — try again later.")
    log.append(now)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(5, ge=1, le=10)
    config: str = DEFAULT_CONFIG


class AskRequest(BaseModel):
    # The model is chosen server-side (CRAG_LLM_MODEL / CRAG_OLLAMA_MODEL), so a
    # public visitor can't point the demo's API key at an arbitrary model.
    question: str = Field(min_length=1, max_length=500)
    k: int = Field(5, ge=1, le=10)
    config: str = DEFAULT_CONFIG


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
    return {
        "configs": SERVED_CONFIGS,
        "labels": {c: CONFIG_LABELS[c] for c in SERVED_CONFIGS},
        "default": DEFAULT_CONFIG,
    }


@app.post("/api/search")
def search(req: SearchRequest) -> dict:
    results = _get_retriever(req.config).search(req.query, k=req.k)
    return {"query": req.query, "config": req.config, "sources": [_to_source(r) for r in results]}


@app.post("/api/ask")
def ask(req: AskRequest, request: Request) -> dict:
    from codebase_rag.generate import generate_answer

    _check_rate_limit(request)
    results = _get_retriever(req.config).search(req.question, k=req.k)
    try:
        answer = generate_answer(req.question, results)
    except RuntimeError as e:
        raise HTTPException(502, f"Generation failed: {e}") from e
    return {
        "question": req.question,
        "config": req.config,
        "answer": answer.text,
        "model": answer.model,
        "sources": [_to_source(r) for r in results],
    }


# --- Code browser -------------------------------------------------------------
# The source never changes within a deployment, so let browsers cache it.
_CACHE = {"Cache-Control": "public, max-age=3600"}


@lru_cache(maxsize=1)
def _file_index() -> tuple[list[dict], frozenset[str]]:
    files = browse.file_index(read_chunks(CHUNKS_PATH))
    return files, frozenset(f["path"] for f in files)


@app.get("/api/files")
def files(response: Response) -> dict:
    response.headers.update(_CACHE)
    return {"repo": "pallets/flask", "commit": FLASK_COMMIT, "files": _file_index()[0]}


@app.get("/api/file")
def file(path: str, response: Response) -> dict:
    index, allowed = _file_index()
    try:
        text = browse.read_source(FLASK_DIR, path, allowed)
    except browse.SourceNotFound:
        raise HTTPException(404, f"Not an indexed file: {path!r}") from None
    language = next(f["language"] for f in index if f["path"] == path)
    response.headers.update(_CACHE)
    return {"path": path, "lines": browse.highlight_lines(text, language)}


@app.get("/api/highlight.css")
def highlight_css() -> Response:
    return Response(browse.highlight_css(), media_type="text/css", headers=_CACHE)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
