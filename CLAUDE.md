# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

This repo is **pre-implementation**. As of this writing it contains only the working spec (`docs/codebase-rag-brief.md`) and an empty README — no source, build system, tests, or committed dependency stack yet. When adding code, you are establishing conventions, not following existing ones. Update this file as the architecture solidifies (especially the Commands section, which is empty because nothing is built).

`docs/codebase-rag-brief.md` is the authoritative spec. Read it before making architectural decisions; the summary below is a map, not a replacement.

## What this is

A Retrieval-Augmented Generation system that answers natural-language questions over a real codebase (definition, conceptual, cross-reference, and behavioral questions). It is a portfolio project, and its stated thesis is the differentiator: **solve code-specific retrieval problems and measure retrieval quality with a real eval harness.** Wiring an LLM to a vector store is the easy part — the value is in chunking, hybrid retrieval, and numbers proving it works.

## Pipeline

```
ingest → AST-aware chunk → index (dense + sparse) → hybrid retrieve → rerank → generate (with citations)
```

## The three things that must be done well

These are the project's reason for existing — treat them as load-bearing, not optional polish:

1. **AST-aware chunking** — chunk along the syntax tree (tree-sitter), respecting function/class boundaries, instead of fixed-size slicing that cuts functions in half. Every chunk carries metadata: file path, symbol name, line range, language, and (stretch) enclosing class/module. This metadata is what makes citations and the eval set possible, so get it right first.

2. **Hybrid retrieval** — dense (code-tuned embeddings) for conceptual queries, BM25/sparse for exact identifier matches where dense embeddings are weak. Fuse with reciprocal rank fusion, then apply a cross-encoder reranker on the merged candidates. Each retriever covers a gap the other leaves; that justification is the point, not "hybrid because a blog said so."

3. **Evaluation harness** — the crown jewel. ~40–60 questions over the target repo, each pinned to known correct source location(s). Measure retrieval recall@k and answer quality (LLM-as-judge or manual). The deliverable is a config-vs-recall comparison table (fixed vs AST chunking; dense-only vs hybrid vs hybrid+rerank). Build this early so every later change can be measured against it.

## Eval set is credibility-critical

For each question store: question text, question type, and the file(s) + line range(s) containing the answer. **Version-pin the eval set to a specific commit of the target repo** so line numbers stay valid. Do not treat this as a chore to rush — the brief flags it as "the project's credibility."

## Suggested build order (from the brief)

1. Ingestion + AST chunking on one repo; manually inspect chunks for intact functions and correct metadata before moving on.
2. Thin end-to-end slice: dense retrieval + generation, so something works start to finish early.
3. Build the eval set.
4. Add BM25 + hybrid fusion + reranker; measure the delta at each step.
5. API + minimal UI + deploy with a live link.
6. README (metrics table, architecture diagram, design tradeoffs).

## Stack (suggested, not yet chosen)

The brief suggests but does not commit to: tree-sitter (parsing), a code-tuned embedding model (verify what's current — this space moves fast), Qdrant or pgvector (vector store), `rank_bm25` or DB full-text search (sparse), a cross-encoder reranker, FastAPI + minimal frontend (serving). Confirm the actual stack from `pyproject.toml`/`requirements.txt`/`package.json` once they exist rather than assuming these.

## Layout

- `src/codebase_rag/chunking/` — AST chunker (`ast_chunker.py`) and the `Chunk` model (`models.py`). `Chunk` is the retrieval unit; its metadata drives both citations and eval scoring.
- `src/codebase_rag/ingest.py` — walks a repo, chunks files, reads/writes chunks as JSONL (`data/chunks.jsonl`).
- `src/codebase_rag/embed.py` — `Embedder` wraps sentence-transformers (lazy torch import). `chunk_embedding_text()` prepends path+symbol before embedding — gives the dense model a little of the identifier signal BM25 gets for free.
- `src/codebase_rag/index.py` — embeds chunks and upserts them to Qdrant (vector + full chunk metadata as payload).
- `src/codebase_rag/retrieve.py` — `Retrieved` result model + `DenseRetriever`. A `Retriever` Protocol is defined so BM25/hybrid/rerank (step 4) drop in without touching callers.
- `src/codebase_rag/generate.py` — answer generation; formats retrieved chunks into a cited context block, instructs answer-only-from-context. Backend by `CRAG_LLM_PROVIDER`: `ollama` (default, local) or `openai` (any OpenAI-compatible API; the hosted demo uses Gemini).
- `src/codebase_rag/qdrant.py` — `get_client(location)`: one cached client per location. An `http(s)://` `CRAG_QDRANT_URL` is a server; anything else is a local directory opened in **embedded mode** (no server). Embedded mode locks its folder, so always go through `get_client` — never construct a second `QdrantClient` on the same path.
- `src/codebase_rag/browse.py` — code browser backend: `file_index()` (file list + symbol outline from the chunks) and `read_source()`, which serves **only** files present in the chunks, an allow-list that rules out path traversal. `highlight_lines()` returns one balanced HTML string per source line via Pygments (`github-dark`, CSS scoped to `.hl`). Pygments token classes are short (`.c` comment, `.n` name, `.k` keyword…): UI classes inside the viewer must not reuse them (hence `.lnum` / `.lcode`).
- `src/codebase_rag/api.py` + `static/index.html` — FastAPI + a dependency-free single-page UI: file tree (hit counts per file) · code viewer (selected chunk highlighted, other retrieved chunks tinted, symbol jump, GitHub link at the pinned commit, `#path:start-end` deep links) · answer & sources (citations in the answer are clickable). Endpoints: `/api/ask`, `/api/search`, `/api/configs`, `/api/files`, `/api/file?path=`, `/api/highlight.css`.
- `src/codebase_rag/netutil.py` — `client_ip()` for the rate limiter (framework-free so base-deps tests cover it).
- `src/codebase_rag/cli.py` — Typer app exposed as `crag`; one subcommand per stage (`ingest`, `inspect`, `index`, `search`, `ask`).
- `src/codebase_rag/config.py` — paths, pinned Flask commit, and model/service settings (all env-overridable via `CRAG_*`). **The eval set is pinned to `FLASK_COMMIT`; changing it invalidates every question's line ranges.**
- `corpus/`, `data/` — git-ignored (vendored repo, generated chunks).
- `Dockerfile` + `deploy/cloudrun/` — the hosted demo (see Deployment).
- `vault/` — **local only, git-ignored**: Obsidian knowledge base for interview prep (start at `vault/Home.md`): how each component works, why, the numbers, and debugging war stories. **When architecture, numbers or deployment change, update the matching vault note** — it's only useful if it matches the code. Notes link with `[[Note Name]]`; keep every link resolving.

## Services & models

- **Qdrant** runs in Docker (`qdrant-crag` container) on `:6333`, backed by the Docker-named volume `qdrant_crag_storage` (a host bind-mount hit a container-user permission error — use the named volume). Start: `docker start qdrant-crag` (or the `docker run` in Commands).
- **Ollama** serves generation locally on `:11434` (default provider; the hosted demo uses Gemini instead — see Deployment). Models pulled: `qwen2.5-coder:3b` (default) and `:7b`.
- **This box has a 4GB GPU (GTX 1650).** The 7B code model spills to CPU and prefill over a RAG-sized context crawls (>180s); the **3B default fits in VRAM**. Keep generation on 3B for the eval loop; `CRAG_OLLAMA_MODEL=qwen2.5-coder:7b crag ask …` for one-off higher-quality answers.
- **Embeddings:** `Alibaba-NLP/gte-modernbert-base` (768-dim, 8192 ctx). Chosen over the code-tuned jina model because jina's custom remote code breaks on transformers 5.x. If revisiting, the constraint is *natively-supported architecture*, not just code-tuned.

## Commands

Tooling is `uv` with the venv pinned to Python 3.12 (the ML stack has no 3.14 wheels yet). Prefix Python invocations with `.venv/bin/` or `uv run`.

- Install / sync deps: `uv sync --extra retrieval --extra generate` (dev group incl. pytest is synced by default; `uv sync` alone prunes anything not declared)
- Vendor the corpus (once): `git clone --depth 1 --branch 3.1.0 https://github.com/pallets/flask.git corpus/flask`
- Start Qdrant (once): `docker run -d --name qdrant-crag -p 6333:6333 -v qdrant_crag_storage:/qdrant/storage qdrant/qdrant` (thereafter `docker start qdrant-crag`)
- Ingest + chunk: `.venv/bin/crag ingest`
- Inspect chunks: `.venv/bin/crag inspect` (add `--symbol Flask.dispatch_request`, or `--show 3`)
- Build the vector index: `.venv/bin/crag index` (embeds all chunks → Qdrant; ~1–2 min on CPU)
- Dense search only: `.venv/bin/crag search "how does url_for work" -k 5`
- End-to-end Q&A: `.venv/bin/crag ask "how does url_for build a URL?" -k 4`
- Rebuild the eval set (after re-ingest): `.venv/bin/crag eval-build`
- Run retrieval eval: `.venv/bin/crag eval --config "AST chunking, dense only"`
- Run tests: `.venv/bin/python -m pytest -q`
- Single test: `.venv/bin/python -m pytest tests/test_ast_chunker.py::test_line_ranges_match_source_exactly -q`

## Deployment (hosted demo)

- Target: **Google Cloud Run** (scale-to-zero container; free tier covers demo traffic, but the project needs a billing account). Hugging Face Spaces was the first choice, but as of Dec 2026 Docker/Gradio Spaces need a paid PRO plan. No GPU on Cloud Run, so generation is **Gemini** via its OpenAI-compatible endpoint, and Qdrant runs **embedded** inside the app.
- **Embedding on CPU is slow** — ModernBERT scales badly with input length without a GPU (≈15 s for one 1.7k-token chunk; queries are ~80 ms). Indexing the 433 chunks takes ~10–20 min in the image (18 min in one local build) vs ~2 min on this box's GPU. Hence the Dockerfile's three stages: `base` (deps) → `index` (copies **only** the modules that determine the index, runs ingest + `build_index(batch_size=4)`) → `final` (app + index outputs). UI/API edits reuse the cached `index` stage. `tests/test_dockerfile.py` fails if the index stage's COPY list misses part of the `ingest`/`index` import closure — update the list when those modules gain imports. CI shares the build cache via Artifact Registry (`crag/codebase-rag-cache:main`, `mode=max`), a separate package so image pruning never touches it.
- The `Dockerfile` installs deps from `uv.lock` but swaps in **CPU-only torch** (filters `torch|triton|nvidia-|cuda-` out of `uv export`). It clones Flask at the pinned tag, verifies `FLASK_COMMIT`, and runs `crag ingest` + `crag index` at **build** time, so the chunks, index and embedding model are in the image (`HF_HUB_OFFLINE=1` at runtime). It keeps `corpus/flask/src` (deletes the rest of the checkout) because the code browser serves those files. Serves on `$PORT` (default 8080). Image ≈1.7 GB, ≈420 MB RAM.
- Runtime config: `GEMINI_API_KEY` (Secret Manager secret `gemini-api-key`) and `CRAG_LLM_MODEL` (env var; no default, because Gemini model names change). Demo guards: `CRAG_API_CONFIGS=dense,bm25,hybrid` (no reranker), `CRAG_ASK_RATE_LIMIT_PER_HOUR=20` (in-memory; exact because `--max-instances 1`), keyed on the client IP Cloud Run *appends* to `X-Forwarded-For` (`CRAG_TRUSTED_PROXY_HOPS=1`, see `netutil.client_ip`). Never key on the leftmost entry: the client controls it, and trusting it let a made-up header bypass the limit. If an external load balancer is ever put in front, set hops to 2. `/api/ask` takes no `model` field, so visitors can't choose which model the key is used for.
- Publish: `deploy/cloudrun/deploy.sh <project> <gemini-model> [region]` builds locally with Docker, pushes to Artifact Registry (repo `crag`), deploys service `codebase-rag` (1 GiB, 1 vCPU, CPU boost, 0–1 instances), and prunes all but the 2 newest images. Idempotent; re-run to ship.
- Live: GCP project `codebase-rag-122226377`, region `us-central1`, model `gemini-3.5-flash-lite` (fallback: `gemini-3.1-flash-lite`; the bigger Flash models 503 on the free tier). Redeploy: `deploy/cloudrun/deploy.sh codebase-rag-122226377 gemini-3.5-flash-lite`. Billing account is INR, so budgets must be in INR (a ₹100 alert exists).
- **CI/CD:** `.github/workflows/deploy.yml` runs tests, then `deploy.sh` with `SKIP_SETUP=1`, on every push to `master` (ignores `**.md`, `docs/**`, `evalset/**`; also runnable manually). Auth is keyless Workload Identity Federation: pool `github`, provider `github-oidc`, which accepts only `thuyavan00/codebase-rag` on `refs/heads/master`, mapped to SA `github-deployer` (roles: `run.admin` on the project, `artifactregistry.repoAdmin` on repo `crag`, `iam.serviceAccountUser` on the compute SA). The model name lives in the workflow's `GEMINI_MODEL`; change it there.
- Keep the Gemini API key in a Google project **without** billing, so Gemini stays on its free tier.
- Local smoke test: `docker build -t codebase-rag . && docker run -p 8080:8080 -e GEMINI_API_KEY=… -e CRAG_LLM_MODEL=… codebase-rag`.

## Eval harness (the crown jewel)

- **Questions are authored by symbol, not line number** — `src/codebase_rag/eval/flask_questions.py` holds `(id, type, question, [(file, symbol)], note)`; `eval/build.py` resolves each symbol to its real line span from the chunks and writes `evalset/flask_3.1.0.json`. An unresolved symbol aborts the build, so the set can never point at a location that doesn't exist. `build.py` also refuses to build if `corpus/flask` isn't at `FLASK_COMMIT`.
- `evalset/` is **version-controlled** (unlike `data/`). Regenerate — never hand-edit — the JSON; edit `flask_questions.py` and run `crag eval-build`.
- **Metrics** (`eval/harness.py`): `hit@k` (≥1 gold span in top-k — the headline) and `span_recall@k` (fraction of a question's gold spans found, for multi-location cross-reference questions). A chunk hits a gold span by **line-range overlap in the same file**, not exact match. Per-type breakdown too.
- 51 questions: definition(14), conceptual(16), cross_reference(9), behavioral(12).
- **Two metrics, two stories.** `hit@k` (overlap) is the brief's recall; `contain@k` (a single chunk fully holds the answer) captures chunk quality. Overlap is lenient to big fixed-size windows, so it barely distinguishes AST from fixed — containment is where AST's advantage shows.

## Retrieval configs & headline results

Build configs via `codebase_rag.retrievers.build_retriever(name)` — `dense | bm25 | hybrid | rerank`. Sparse is in-process `rank_bm25` with code-aware tokenization (`sparse.py`); fusion is RRF (`fuse.py`, k=60); reranker is a cross-encoder (`rerank.py`). Fixed-size baseline lives in a separate Qdrant collection (`flask_chunks_fixed`); regenerate with `crag ingest --strategy fixed --out data/chunks_fixed.jsonl` + `crag index --chunks … --collection flask_chunks_fixed`. Reproduce the whole table with `crag eval-table`.

| Config | recall@5 | contain@5 |
|---|---|---|
| Fixed-size, dense | 84.3% | 33.3% |
| AST, dense | 84.3% | 74.5% |
| AST, hybrid | **92.2%** | **82.4%** |
| AST, hybrid + rerank | 88.2% | 78.4% |

- **AST chunking** ≈ doubles containment (whole-unit retrieval): 74.5% vs 33.3% at contain@5, dense.
- **Hybrid** lifts recall@5 84.3%→92.2%, driven by BM25 taking cross_reference@5 from 44%→~89% (BM25-only hits 100% there).
- **The reranker (bge-reranker-base) does NOT help** — it trades recall for precision (recall@5 92.2%→88.2%; sharpens definition@3 to 100% but hurts conceptual). Kept as a config and reported honestly; a code-tuned cross-encoder would be the fix. Don't present rerank as the winner — hybrid is.

## Chunking design notes

- Cut only on real AST boundaries (whole function / method / class), never fixed-size. A method chunk's first line starts at the `def` token, so it omits that line's leading indentation — expected, and line ranges stay accurate.
- A class becomes a header chunk (signature + docstring + class-level attributes, up to the first method) plus one `method` chunk per method (`symbol = Class.method`). Method bodies are not duplicated in the header.
- `MAX_CHUNK_CHARS` (in `ast_chunker.py`) is sized to the dense embedding model's context window so chunks are never truncated at embed time. Only genuinely huge constructs split, into contiguous numbered parts (`part` / `part_of`). If you change the embedding model, re-check this cap against its token limit.
- Invariant worth preserving: a chunk's `text` always equals its source `[start_line, end_line]` range (modulo first-line indent on part 0). `test_line_ranges_match_source_exactly` guards it.
