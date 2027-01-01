# Codebase RAG — AST-aware, hybrid, *measured* code Q&A

Natural-language question answering over a real codebase ([Flask](https://github.com/pallets/flask)), built to do the two things generic "chat with your repo" demos skip: **solve code-specific retrieval problems, and measure retrieval quality with a real evaluation harness.**

The headline result:

> **AST-aware chunking plus hybrid retrieval lifts recall@5 from 84.3% to 92.2%, and more than doubles whole-unit retrieval (contain@5 33.3% → 82.4%) versus a naive fixed-size + dense baseline.** Every number here is reproducible with one command against a 51-question, commit-pinned eval set.

🔗 **Live demo: [codebase-rag-609251500413.us-central1.run.app](https://codebase-rag-609251500413.us-central1.run.app)** — ask anything about Flask's source; answers cite file and line range, and the cited code opens in a built-in code browser with the retrieved lines highlighted. (Scales to zero when idle, so the first visit may take ~30 s.)

📖 For the full engineering rationale — data flow, chunking algorithm, retrieval math, and the complete per-question-type eval breakdown — see **[docs/DESIGN.md](docs/DESIGN.md)**.

## Why RAG (and not long-context or fine-tuning)?

A codebase is far larger than any context window and changes constantly. **Fine-tuning** bakes in knowledge that goes stale on the next commit and can't cite its sources. **Long-context** (paste the whole repo) is expensive per query, dilutes attention across irrelevant files, and still hits a ceiling on real projects. **RAG** fetches only the relevant code per question, cites exact source locations, and updates by re-indexing — the right fit for a living codebase where *provenance* matters.

## What it answers

Four question types, each a different retrieval challenge:

| Type | Example | Hard because |
|---|---|---|
| **Definition** | "Where is `url_for` defined?" | exact symbol match |
| **Conceptual** | "How does request dispatching work?" | semantic, spans functions |
| **Cross-reference** | "What calls `full_dispatch_request`?" | the *caller*, not the definition |
| **Behavioral** | "What happens when a view returns a string?" | maps intent → handling code |

## Architecture

```
                 ┌─────────────────────────── ingest ───────────────────────────┐
   Flask 3.1.0 → │  tree-sitter AST chunker → whole functions/methods/classes    │
   (pinned)      │  + metadata (file, symbol, line range, parent scope)          │
                 └───────────────────────────────┬───────────────────────────────┘
                                                  │  chunks.jsonl
                          ┌───────────────────────┴───────────────────────┐
                          ▼                                                ▼
              dense embeddings (gte-modernbert)                  BM25 (code-aware tokens)
                   → Qdrant vector search                          → in-process sparse
                          └───────────────────┬───────────────────┘
                                              ▼
                                Reciprocal Rank Fusion (RRF)
                                              ▼
                              [optional cross-encoder rerank]
                                              ▼
                            top-k cited chunks → LLM (Ollama) → grounded answer
                                              ▲
                    ┌─────────────────────────┴─────────────────────────┐
                    │  eval harness: 51 commit-pinned Q&A, recall@k      │
                    │  swap any stage, re-measure the delta              │
                    └────────────────────────────────────────────────────┘
```

## The three differentiators

### 1. AST-aware chunking
Fixed-size chunking slices functions in half — a chunk starting mid-body has no signature, no docstring, no symbol name, so it matches poorly on *both* conceptual and exact-symbol queries. Instead, [`ast_chunker.py`](src/codebase_rag/chunking/ast_chunker.py) walks the tree-sitter syntax tree and cuts only on real boundaries: whole functions, whole methods, and a class "header" chunk (signature + docstring + class attributes) plus one chunk per method. Every chunk carries `file · symbol · line range · language · parent scope`.

The payoff is clearest under **containment** recall (does one retrieved chunk *fully hold* the answer?): AST chunking scores **74.5%** at contain@5 vs fixed-size's **33.3%** — because fixed windows fragment the very functions the answer lives in.

### 2. Hybrid retrieval — with a justification, not a vibe
Code queries are bimodal. "How does login work" is semantic → **dense** embeddings win. "What calls `refresh_token`" is an exact identifier → **BM25** wins (dense embeddings blur exact names). Measured on this eval set:

- dense-only gets **conceptual@5 = 100%** but **cross-reference@5 = 44%**
- BM25-only *inverts* that: **cross-reference@5 = 100%**, conceptual@5 = 69%

Neither is sufficient alone. Fusing them with [Reciprocal Rank Fusion](src/codebase_rag/fuse.py) captures both strengths — hybrid takes cross-reference@5 to ~89% while keeping conceptual high, for **92.2% overall recall@5**.

### 3. The evaluation harness (the point of the project)
[`evalset/flask_3.1.0.json`](evalset/flask_3.1.0.json) — **51 questions pinned to a specific Flask commit** so line numbers stay valid. Questions are authored by *symbol reference* and auto-resolved to line spans from the chunks ([`flask_questions.py`](src/codebase_rag/eval/flask_questions.py)), so the set is correct by construction — an unresolved symbol fails the build. Two metrics: `recall@k` (overlap — the standard "did the right chunk make the cut") and `contain@k` (strict — one chunk holds the whole answer). Full per-type breakdowns included.

## Results

`pallets/flask` @ `ab814966` · n = 51 · reproduce with `crag eval-table`

| Config | recall@1 | recall@5 | recall@10 | contain@5 |
|---|---|---|---|---|
| Fixed-size chunking, dense only | 54.9% | 84.3% | 96.1% | 33.3% |
| Fixed-size chunking, hybrid | 49.0% | 90.2% | 98.0% | 39.2% |
| AST chunking, dense only | 54.9% | 84.3% | 94.1% | 74.5% |
| AST chunking, BM25 only | 33.3% | 80.4% | 90.2% | 72.5% |
| **AST chunking, hybrid (dense+BM25)** | 37.3% | **92.2%** | 98.0% | **82.4%** |
| AST chunking, hybrid + rerank | 39.2% | 88.2% | 96.1% | 78.4% |

**Reading the table.** Compare rows 1 & 3: overlap-recall barely moves (84.3% → 84.3%) but containment leaps (33.3% → 74.5%) — that's the AST advantage, invisible to a lenient metric. Compare rows 3 & 5: hybrid adds +8 points of recall@5 by fixing exactly the cross-reference queries dense retrieval fails.

**An honest negative result.** The cross-encoder reranker (`bge-reranker-base`) *lowered* recall@5 (92.2% → 88.2%). A general-domain reranker sharpens exact-match precision (it pushed definition@3 to 100%) but misjudges code-*conceptual* relevance, so it demotes correct conceptual chunks. The takeaway isn't "add a reranker because the blog said so" — it's that a reranker needs to be *code-aware* to help here. Kept in the pipeline as a config, reported as measured.

## Design decisions & tradeoffs

- **Embeddings: `gte-modernbert-base`, not a code-tuned model.** The obvious pick (`jina-embeddings-v2-base-code`) ships custom model code that breaks on current `transformers`. Rather than pin an old stack, I chose a natively-supported 8192-context model. Tradeoff: gave up code-specific pretraining for reproducibility — and hybrid retrieval covers the exact-symbol gap that a code embedder would have helped with anyway.
- **Chunk cap sized to the embedding window**, so chunks are never silently truncated at embed time. Only the largest handful of methods split — into contiguous, numbered, still-citable parts.
- **BM25 in-process, dense in Qdrant.** Keeps the sparse path transparent and easy to reason about for the eval; Qdrant does the ANN heavy lifting. RRF avoids having to calibrate cosine scores against BM25 scores (different scales).
- **Local generation via Ollama (`qwen2.5-coder`).** No API keys, fully reproducible. Defaults to the 3B model because it fits a 4GB GPU; the 7B spills to CPU and prefill over a RAG context crawls.
- **Hosted demo swaps only the edges.** Free hosts have no GPU, so the demo (on Cloud Run) generates with Gemini through its OpenAI-compatible API, and runs Qdrant in embedded mode (433 chunks don't need a database server). Retrieval — the part the eval measures — is identical to local.

## What I'd do differently at scale

- **Call-graph-aware retrieval** for cross-reference questions. "What calls X" is fundamentally a graph query; today the *definition* of X out-ranks its callers on both retrievers. A lightweight static call graph (or agentic two-hop: find definition → find references) would push cross-reference@1 up sharply.
- **A code-tuned cross-encoder** so reranking helps instead of hurts.
- **Incremental indexing** keyed on git diffs instead of full re-index.
- **Multi-repo + multi-language** — the chunker is already language-pluggable via tree-sitter; the eval methodology generalizes unchanged.
- **Answer-quality eval** (LLM-as-judge on faithfulness) alongside retrieval recall, to close the loop from "retrieved the right code" to "answered correctly."

## Quickstart

Requires [`uv`](https://docs.astral.sh/uv/), Docker, and [Ollama](https://ollama.com/).

```bash
# 1. deps (venv pinned to Python 3.12 for the ML stack)
uv sync --extra retrieval --extra generate --extra serve

# 2. vendor the corpus at the pinned commit
git clone --depth 1 --branch 3.1.0 https://github.com/pallets/flask.git corpus/flask

# 3. services + models
docker run -d --name qdrant-crag -p 6333:6333 -v qdrant_crag_storage:/qdrant/storage qdrant/qdrant
ollama pull qwen2.5-coder:3b

# 4. build the index
uv run crag ingest          # AST-chunk Flask
uv run crag index           # embed → Qdrant

# 5. ask
uv run crag ask "How does url_for build a URL?"
uv run crag search "what calls full_dispatch_request" -k 5

# 6. measure
uv run crag eval -r hybrid  # recall@k for one config
uv run crag eval-table      # the full comparison table above

# 7. serve the web UI
uv run uvicorn codebase_rag.api:app   # → http://localhost:8000
```

### Switching generation servers

The local default uses Ollama's Chat Completions API at
`http://localhost:11434/v1` with `qwen2.5-coder:3b`. To use a local vLLM
server instead, set the model ID reported by that server and restart the CLI or API.

```bash
export CRAG_LLM_PROVIDER=openai
export CRAG_LLM_BASE_URL=http://127.0.0.1:8000/v1
export CRAG_LLM_MODEL=your-served-model
export CRAG_LLM_TIMEOUT=180
uv run crag ask "Where does Flask dispatch a request?"
```

Use the API root, including any version prefix. The client appends
`/chat/completions`. Set `CRAG_LLM_API_KEY` for a server that requires a bearer
token. A custom server never inherits `GEMINI_API_KEY`. The question and retrieved
source snippets go to the selected server, so check the address before using
private code. With `openai` and no base URL the hosted demo still targets Gemini.

To return to local defaults, unset the four variables above and the optional key.
The local `ollama` backend still accepts `CRAG_OLLAMA_URL` and `CRAG_OLLAMA_MODEL`
for one release. An explicit `--model` overrides `CRAG_LLM_MODEL`, which in turn
overrides the older model variable. The timeout is in seconds.

## Project layout

```
src/codebase_rag/
  chunking/        AST chunker + Chunk model + fixed-size baseline
  ingest.py        walk repo → chunks.jsonl
  embed.py         dense embeddings (sentence-transformers)
  index.py         Qdrant collection build
  sparse.py        BM25 with code-aware tokenization
  retrieve.py      dense retriever + Retriever protocol
  fuse.py          reciprocal rank fusion (hybrid)
  rerank.py        cross-encoder reranker
  generate.py      answer generation with citations (Ollama, or any OpenAI-compatible API)
  qdrant.py        shared Qdrant client: server URL or embedded local directory
  eval/            schema · harness (recall@k) · authored questions · comparison table
  api.py           FastAPI service (Q&A, search, code-browser endpoints)
  browse.py        code browser: indexed file tree + Pygments-highlighted source
  static/          single-page UI: file tree · code viewer · answer & sources
evalset/           the version-controlled, commit-pinned eval set
Dockerfile         self-contained demo image (CPU torch, index built in)
deploy/cloudrun/   Cloud Run deploy script
```

## Live demo

**[Open the live demo →](https://codebase-rag-609251500413.us-central1.run.app)**

The demo runs as one Docker image on **Google Cloud Run**: FastAPI + UI, with the embedding model and vector index built into the image, and Gemini for generation. It scales to zero when idle, so the first visit after a quiet spell takes 20–40 s to start.

Run the same image locally:

```bash
docker build -t codebase-rag .
docker run -p 8080:8080 -e GEMINI_API_KEY=... -e CRAG_LLM_MODEL=<gemini model> codebase-rag
```

Deploy (one-time setup: install the `gcloud` CLI, `gcloud auth login`, and a GCP project with billing enabled):

```bash
printf '%s' "$GEMINI_API_KEY" | gcloud secrets create gemini-api-key --project <project> --data-file=-
deploy/cloudrun/deploy.sh <project> <gemini model> [region]
```

Every push to `master` is tested and redeployed by GitHub Actions (`.github/workflows/deploy.yml`), using keyless Workload Identity Federation, so no Google credentials are stored in GitHub. The live demo uses `gemini-3.5-flash-lite` and serves dense, BM25 and hybrid (no reranker), runs at most one instance, and caps `/api/ask` at 20 calls per IP per hour.
