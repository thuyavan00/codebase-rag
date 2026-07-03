"""Answer generation over retrieved code, grounded with source citations.

Backed by a local Ollama model. The generator is deliberately thin: it formats
retrieved chunks into a context block, instructs the model to answer only from
that context and cite sources, and returns the answer plus the chunks used.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from pydantic import BaseModel

from codebase_rag.config import OLLAMA_MODEL, OLLAMA_URL
from codebase_rag.retrieve import Retrieved

SYSTEM_PROMPT = """You are a precise code-Q&A assistant answering questions about \
a specific codebase. Answer ONLY from the provided context snippets. Each snippet \
is labeled with its source location. Rules:
- Ground every claim in the snippets. If the answer isn't in the context, say so \
plainly rather than guessing.
- Cite the source location(s) you used, e.g. (src/flask/app.py:879-902).
- Be concise and concrete. Prefer naming the exact function/class and file."""


class Answer(BaseModel):
    question: str
    text: str
    used: list[Retrieved]
    model: str


def _format_context(chunks: list[Retrieved]) -> str:
    blocks = []
    for i, r in enumerate(chunks, 1):
        blocks.append(f"[{i}] {r.citation}\n```{r.chunk.language}\n{r.chunk.text}\n```")
    return "\n\n".join(blocks)


def build_prompt(question: str, chunks: list[Retrieved]) -> str:
    return (
        f"Context snippets from the codebase:\n\n{_format_context(chunks)}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above, citing source locations:"
    )


def _ollama_generate(prompt: str, *, model: str, url: str, timeout: float) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {"temperature": 0.1},
    }
    req = urllib.request.Request(
        f"{url}/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())["response"].strip()
    except urllib.error.URLError as e:  # pragma: no cover - network/setup dependent
        raise RuntimeError(
            f"Ollama request failed ({e}). Is `ollama serve` running and '{model}' pulled?"
        ) from e


def generate_answer(
    question: str,
    chunks: list[Retrieved],
    *,
    model: str = OLLAMA_MODEL,
    url: str = OLLAMA_URL,
    timeout: float = 180.0,
) -> Answer:
    text = _ollama_generate(build_prompt(question, chunks), model=model, url=url, timeout=timeout)
    return Answer(question=question, text=text, used=chunks, model=model)
