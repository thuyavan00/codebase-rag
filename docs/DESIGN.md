# Design — Codebase RAG

A deep dive into how the system works and why it's built this way. The
[README](../README.md) is the elevator pitch; [CLAUDE.md](../CLAUDE.md) is the
operational cheat-sheet; this document is the engineering rationale — the data
flow, the algorithms, the retrieval math, and the full evaluation methodology
and results.

**Target corpus:** `pallets/flask` @ `ab814966` (the 3.1.0 tag), pinned so eval
line numbers stay valid. **Scope:** Python, one repo, the full pipeline plus a
measured comparison across chunking and retrieval strategies.

---

## 1. End-to-end data flow

There are two phases: an **offline build** (run once per corpus version) and an
**online query** (per question).

```
OFFLINE BUILD
  corpus/flask/**/*.py
        │  ingest.py: walk files, skip tests/docs/examples
        ▼
  AST chunker (ast_chunker.py)              ── tree-sitter parse, cut on boundaries
        │  → List[Chunk] with metadata
        ▼
  data/chunks.jsonl                         ── one self-describing chunk per line
        ├──────────────► embed.py + index.py: gte-modernbert → Qdrant collection
        └──────────────► (loaded in-process for BM25 at query time)

ONLINE QUERY
  question ──► retriever (dense | bm25 | hybrid | rerank)
                   │  dense: embed query → Qdrant ANN
                   │  bm25 : tokenize query → in-process Okapi BM25
                   │  hybrid: RRF-fuse dense + bm25
                   │  rerank: cross-encoder reorders fused candidates
                   ▼
             top-k Retrieved (chunk + score + citation)
                   │
                   ├──► generate.py: format cited context → Ollama → grounded answer
                   └──► eval/harness.py: score top-k against gold spans → recall@k
```

The key architectural choice: **`Chunk` is the single unit that flows through
every stage.** It is created once by the chunker and carries all the metadata
(file, symbol, line range, language, parent scope, split-part info) needed by
indexing, retrieval, citation, and evaluation. Nothing downstream re-parses
source. `data/chunks.jsonl` is the contract between offline and online.

---

## 2. Chunking (the first differentiator)

### The problem with fixed-size chunking
Splitting source every *N* characters or lines cuts functions mid-body. A chunk
that begins after the `def` line has no signature, no docstring, and no symbol
name — so it embeds poorly (the vector averages over a fragment with no
identity) *and* matches poorly on identifier search (the name isn't in it). The
`fixed_chunker.py` baseline exists precisely to quantify this failure.

### The AST walk (`ast_chunker.py`)
The chunker parses each file with tree-sitter and walks the top-level named
children of the module:

- **`function_definition`** (incl. `decorated_definition` wrapping one) → one
  `function` chunk. Decorators are included because the node span starts at the
  first decorator.
- **`class_definition`** → decomposed by `_chunk_class`:
  - a **header chunk** spanning from the class keyword to *just before the first
    method* — this captures the class signature, docstring, and all class-level
    attributes, without duplicating method bodies. (An earlier version stopped
    at `body.start_byte`, which silently dropped the docstring and attributes —
    caught during manual chunk inspection.)
  - one **`method` chunk per method**, with `symbol = "Class.method"` and
    `parent_symbol = "Class"`. Nested classes recurse.
- **Everything else** at module level (imports, module docstring, constants,
  `if __name__` blocks) → coalesced into `module` chunks, so nothing is lost but
  we don't emit a chunk per import line.

### Size cap and splitting
`MAX_CHUNK_CHARS = 4000` is sized to the embedding model's context window
(~1000 tokens, well inside gte-modernbert's 8192) so **chunks are never silently
truncated at embed time**. A construct larger than the cap is split at line
boundaries (never mid-line) into contiguous, numbered parts (`part` / `part_of`).
This is the one place the chunker falls back from "semantic unit" to "window" —
made explicit in metadata, not silent. On Flask only ~19 of 433 chunks split.

### The invariant
Every chunk's `text` equals its source `[start_line, end_line]` range (modulo
the first line's leading indentation, since tree-sitter node spans start at the
token, not column 0). This is asserted in `test_line_ranges_match_source_exactly`
and was verified across all 433 chunks — it's what makes line-range citations
and overlap-based eval scoring trustworthy.

### Result on Flask
433 chunks from 24 files: 278 method, 70 function, 49 class-header, 36 module.

---

## 3. Embedding and indexing

- **Model:** `Alibaba-NLP/gte-modernbert-base` — 768-dim, 8192-token context,
  ModernBERT architecture (natively supported by `transformers`). See §7 for why
  not a code-tuned model.
- **What gets embedded** (`chunk_embedding_text`): the chunk text prefixed with
  its file path and symbol. This hands the dense model a little of the
  identifier signal BM25 gets for free, measurably helping definition queries
  without hurting conceptual ones.
- **Storage:** Qdrant, one point per chunk — the embedding vector plus the full
  `Chunk` as JSON payload, so retrieval returns everything needed to cite and
  score without touching `chunks.jsonl`. Distance = cosine (vectors are
  L2-normalized, so dot product = cosine). The fixed-size baseline lives in a
  separate collection (`flask_chunks_fixed`) for clean A/B comparison.

---

## 4. Retrieval (the second differentiator)

Code queries are bimodal, and the eval proves each retriever covers the other's
blind spot (§6). All retrievers implement one `search(query, k) -> List[Retrieved]`
protocol, so the generator and eval harness are agnostic to which is used.

### Dense (`retrieve.py`)
Embed the query with the same model, ANN search in Qdrant, return top-k by
cosine. Strong on **conceptual** questions ("how does X work") where meaning,
not exact tokens, matters.

### Sparse — BM25 (`sparse.py`)
In-process Okapi BM25 (`rank_bm25`) over the chunk corpus. The critical piece is
**code-aware tokenization**: each identifier is emitted both whole *and* split
into its snake_case / camelCase parts. So `full_dispatch_request` indexes as
`full_dispatch_request`, `full`, `dispatch`, `request` — a query for the whole
name scores an exact hit, and partial queries still match. The chunk's symbol is
repeated in the indexed text so exact-name queries rank it strongly. Strong on
**cross-reference** and **definition** questions where the identifier is the query.

Keeping BM25 in-process (rather than Qdrant's sparse vectors) keeps the sparse
path transparent and easy to reason about for the eval — the whole scoring
function is visible in one small module.

### Hybrid — Reciprocal Rank Fusion (`fuse.py`)
Dense cosine scores (~0.7) and BM25 scores (~25) live on completely different
scales, so we fuse by **rank, not score**. Each base retriever returns
`fetch_k = 30` candidates; a chunk's fused score is:

```
score(c) = Σ_retrievers  1 / (RRF_K + rank_r(c) + 1)      RRF_K = 60, rank 0-based
```

Chunks retrieved by both retrievers accumulate contributions and rise;
`fetch_k = 30` ensures a chunk ranked low by one retriever still survives to be
boosted by the other. RRF is the clean, calibration-free default the brief calls
for — no score normalization to tune.

### Reranking (`rerank.py`)
A cross-encoder (`BAAI/bge-reranker-base`) scores each `(query, chunk)` pair
*jointly* — more precise than the bi-encoder's separate embeddings, but too slow
for the whole corpus. So it's used as a reranker: pull `fetch_k = 30` candidates
from the hybrid retriever, rescore, return the top-k. **On this task it did not
help** — see §6 and §7.

---

## 5. Generation (`generate.py`)

Thin and grounding-focused. Retrieved chunks are formatted into a numbered
context block, each labeled with its citation (`symbol (file:start-end)`). The
system prompt instructs the model to answer **only** from the context, to say so
when the answer isn't present, and to cite the source locations it used.
Backed by a local Ollama model (`qwen2.5-coder:3b` by default — it fits the 4GB
GPU). Both local and hosted generation send one Chat Completions request with
the same system message, cited user context and temperature (0.1). The default
Ollama route adds `/v1` once to the local server root and sends no credentials.
The `openai` route uses the configured API root verbatim apart from trailing
slashes. Only the default Gemini endpoint can use the Gemini key. The
[server settings](../README.md#switching-generation-servers) leave retrieval
and the evaluation corpus unchanged.

---

## 6. Evaluation (the third differentiator — the point of the project)

### The eval set
51 questions in `evalset/flask_3.1.0.json`, balanced across the four types:
definition (14), conceptual (16), cross-reference (9), behavioral (12).

**Authored by symbol, resolved to lines.** Questions are written in
`flask_questions.py` as `(id, type, question, [(file, symbol)], note)`. The build
step (`eval/build.py`) resolves each `(file, symbol)` to its concrete line span
using the ingested chunks and writes the pinned JSON. This makes the set **correct
by construction**: an unresolved symbol aborts the build, and the build refuses
to run unless `corpus/flask` is at the pinned commit. No hand-counted line
numbers to rot. Cross-reference gold points at the *caller* method — each verified
by grepping the actual call site (e.g. `full_dispatch_request` is called in
`wsgi_app` at `app.py:1511`).

### Two metrics, because they measure different things
A retrieved chunk is scored against each gold span by line-range relationship in
the same file:

- **`hit@k` (overlap)** — does any top-k chunk's `[start, end]` *intersect* a
  gold span? This is the brief's recall@k: "did the correct chunk make the cut."
- **`contain@k` (containment)** — does any top-k chunk *fully enclose* a gold
  span (`chunk.start ≤ gold.start ∧ chunk.end ≥ gold.end`)? This measures
  whole-unit retrieval — did we get a chunk that holds the *entire* answer.
- **`span_recall@k`** — for multi-location questions, the mean fraction of a
  question's gold spans found in top-k (rewards finding *all* callers, not just one).

Why two? Overlap is **lenient to big fixed-size windows**: a 40-line window
"overlaps" a gold function just by touching its line range, even if it contains
only a fragment. Containment exposes that — it's where AST chunking's advantage
becomes visible (§ below). All metrics are computed from a single top-max(k)
retrieval per question, sliced per k.

### Full results

`pallets/flask` @ `ab814966` · n = 51 · reproduce with `crag eval-table`

**Both axes — chunking strategy × retrieval:**

| Config | recall@1 | recall@5 | recall@10 | contain@1 | contain@5 | contain@10 |
|---|---|---|---|---|---|---|
| Fixed-size, dense only | 54.9% | 84.3% | 96.1% | 19.6% | 33.3% | 47.1% |
| Fixed-size, hybrid | 49.0% | 90.2% | 98.0% | 13.7% | 39.2% | 45.1% |
| AST, dense only | 54.9% | 84.3% | 94.1% | 47.1% | 74.5% | 84.3% |
| AST, BM25 only | 33.3% | 80.4% | 90.2% | 27.5% | 72.5% | 80.4% |
| **AST, hybrid (dense+BM25)** | 37.3% | **92.2%** | 98.0% | 31.4% | **82.4%** | 88.2% |
| AST, hybrid + rerank | 39.2% | 88.2% | 96.1% | 31.4% | 78.4% | 86.3% |

**Per-type recall@5 (AST chunking) — the retrieval story:**

| Question type | dense | BM25 | hybrid | rerank |
|---|---|---|---|---|
| definition | 85.7% | 85.7% | 100.0% | 100.0% |
| conceptual | 100.0% | 68.8% | 93.8% | 68.8% |
| cross_reference | 44.4% | 100.0% | 88.9% | 100.0% |
| behavioral | 91.7% | 75.0% | 83.3% | 91.7% |

### Reading the results

1. **AST chunking is a whole-unit-retrieval win, invisible to overlap.** Fixed vs
   AST at dense-only: overlap recall@5 is *identical* (84.3%), but containment@5
   jumps 33.3% → 74.5%. Fixed windows touch the answer's line range but rarely
   hold the whole function; AST chunks are the function. If you only looked at
   the lenient metric, you'd wrongly conclude chunking doesn't matter.

2. **Hybrid is a retrieval win, driven entirely by cross-reference.** The per-type
   table is the proof: dense owns conceptual (100%) but fails cross-reference
   (44%); BM25 inverts it (cross-reference 100%, conceptual 69%). Fusing them
   lifts overall recall@5 from 84.3% to **92.2%** and takes cross-reference from
   44% to 89% — each retriever patching the other's hole.

3. **The reranker traded recall for precision — a negative result, kept honest.**
   Hybrid+rerank *lowered* recall@5 (92.2% → 88.2%). It sharpened exact-match
   types (definition@3 → 100%) but tanked conceptual@5 (93.8% → 68.8%): a
   general-domain cross-encoder misjudges code-*conceptual* relevance and demotes
   correct conceptual chunks below the cutoff. It's kept as a selectable config
   and reported as measured; the fix would be a code-tuned cross-encoder.
   **Hybrid, not hybrid+rerank, is the recommended config.**

---

## 7. Key design decisions & tradeoffs

- **gte-modernbert over a code-tuned embedder.** The obvious choice,
  `jinaai/jina-embeddings-v2-base-code`, ships custom model code that imports a
  helper removed in `transformers` 5.x — it fails to load. Rather than pin an old
  transformers/sentence-transformers stack (and fight the resolver against torch
  2.x), I chose a natively-supported 8192-context model. The constraint that
  actually matters is *natively-supported architecture*, not "code-tuned" — and
  hybrid retrieval closes the exact-symbol gap a code embedder would have helped
  with anyway.

- **RRF over score-weighted fusion.** Weighted fusion needs the dense and sparse
  score distributions calibrated against each other and re-tuned per corpus. RRF
  needs one constant (`RRF_K = 60`) and is robust. For a project whose thesis is
  *measurement*, a fusion method with no hidden knobs is the honest default.

- **BM25 in-process, dense in Qdrant.** Splits responsibility along the grain:
  Qdrant does ANN at scale; BM25 stays a small, fully-visible scoring function
  that's easy to reason about and debug during eval work.

- **Local generation via Ollama.** No API keys, fully reproducible, zero
  per-query cost. Default 3B model is a hardware accommodation (4GB GPU), swap to
  7B via `CRAG_OLLAMA_MODEL` when VRAM allows.

- **Eval authored by symbol, not line number.** The single most important
  correctness decision. Line-numbered gold rots the moment the corpus moves;
  symbol-resolved gold is regenerated from the chunks and validated on every
  build. This is why the set can be trusted as "credibility."

---

## 8. Known limitations & future work

- **Cross-reference@1 is low across all configs (~11%).** "What calls X" is
  fundamentally a graph query, and today the *definition* of X out-ranks its
  callers on both dense and sparse (the definition contains the name most). The
  right fix is **call-graph-aware retrieval** — a static call graph, or an
  agentic two-hop (find definition → find references) — which would push
  cross-reference@1 up sharply. This is the highest-value next step.

- **A code-tuned cross-encoder** would likely turn the reranker from a
  net-negative into a net-positive.

- **Answer-quality evaluation** (LLM-as-judge on faithfulness/correctness) is not
  yet built — only retrieval recall is measured. That closes the loop from
  "retrieved the right code" to "answered correctly."

- **Incremental indexing** keyed on git diffs, instead of full re-index, for
  large or fast-moving repos.

- **Multi-repo / multi-language.** The chunker is already language-pluggable via
  tree-sitter (only the language grammar and a small dispatch change); the eval
  methodology generalizes unchanged.

---

## 9. Module map

| Module | Responsibility |
|---|---|
| `chunking/ast_chunker.py` | AST-aware chunking (the core differentiator) |
| `chunking/fixed_chunker.py` | Fixed-size baseline for the A/B comparison |
| `chunking/models.py` | The `Chunk` model — unit of retrieval |
| `ingest.py` | Walk repo → `chunks.jsonl` |
| `embed.py` | Dense embeddings |
| `index.py` | Qdrant collection build |
| `retrieve.py` | Dense retriever + `Retriever` protocol |
| `sparse.py` | BM25 + code-aware tokenization |
| `fuse.py` | Reciprocal rank fusion (hybrid) |
| `rerank.py` | Cross-encoder reranker |
| `retrievers.py` | Config-name → pipeline factory |
| `generate.py` | Ollama answer generation with citations |
| `eval/` | Schema, symbol resolver, harness (recall@k), authored questions, table |
| `api.py` + `static/` | FastAPI service + single-page UI |
| `cli.py` | `crag` command-line entry point |
