"""Answer generation over retrieved code, grounded with source citations.

Two backends: a local Ollama model (default, for development and the eval loop)
and any OpenAI-compatible chat-completions API (the hosted demo uses Gemini this
way). Pick with CRAG_LLM_PROVIDER. The generator is deliberately thin: it formats
retrieved chunks into a context block, instructs the model to answer only from
that context and cite sources, and returns the answer plus the chunks used.
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request

from pydantic import BaseModel

from codebase_rag.config import GEMINI_BASE_URL, LLM_PROVIDER, default_model, generation_endpoint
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


def _openai_generate(
    prompt: str, *, model: str, base_url: str, api_key: str, timeout: float
) -> str:
    if not model:
        raise RuntimeError("Set CRAG_LLM_MODEL to a model your API key can use.")
    if base_url == GEMINI_BASE_URL and not api_key:
        raise RuntimeError("Set CRAG_LLM_API_KEY (or GEMINI_API_KEY).")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read())
    except urllib.error.HTTPError as e:  # pragma: no cover - network dependent
        detail = e.read().decode(errors="replace")[:500]
        raise RuntimeError(f"LLM API returned {e.code}: {detail}") from e
    except urllib.error.URLError as e:  # pragma: no cover - network dependent
        raise RuntimeError(f"LLM API request failed ({e}).") from e
    return (body["choices"][0]["message"]["content"] or "").strip()


def generate_answer(
    question: str,
    chunks: list[Retrieved],
    *,
    model: str | None = None,
    provider: str = LLM_PROVIDER,
    timeout: float | None = None,
) -> Answer:
    base_url, key = generation_endpoint(provider)
    model = model or default_model(provider)
    if timeout is None:
        timeout = float(os.getenv("CRAG_LLM_TIMEOUT", "180"))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("CRAG_LLM_TIMEOUT must be a positive number of seconds")
    text = _openai_generate(
        build_prompt(question, chunks),
        model=model,
        base_url=base_url,
        api_key=key,
        timeout=timeout,
    )
    return Answer(question=question, text=text, used=chunks, model=model)
