# Codebase RAG — Project Brief

A portfolio-grade Retrieval-Augmented Generation system that answers natural-language questions over a real codebase. This brief is meant to be dropped into the repo and used as the working spec — point Claude Code at it to start building.

## Goal

Build a code Q&A system that stands out from the generic "chat with your PDF" RAG project. The differentiation thesis is deliberate: **solve code-specific retrieval problems, and measure retrieval quality.** Wiring an LLM to a vector store is the easy part; the portfolio value comes from the chunking strategy, the hybrid retrieval, and — above all — a real evaluation harness with numbers to show for it.

## What it does

Natural-language Q&A over a chosen open-source repository. Target question types:
- **Definition** — "Where is `authenticate_user` defined?"
- **Conceptual** — "How does the auth flow work?"
- **Cross-reference** — "What calls `refresh_token`?"
- **Behavioral** — "What happens when a request fails validation?"

## Pipeline

```
ingest → AST-aware chunk → index (dense + sparse) → hybrid retrieve → rerank → generate (with source citations)
```

## The three differentiators (these are the interview talking points)

### 1. AST-aware chunking
Fixed-size chunking slices functions in half and destroys meaning. Instead, chunk along the syntax tree using **tree-sitter**, respecting function and class boundaries. Attach rich metadata to every chunk: file path, symbol name, line range, language, and (stretch) enclosing class/module. Being able to explain *why* prose-style chunking fails on code is the judgment signal.

### 2. Hybrid retrieval — with a real justification
- **Dense** (code-tuned embeddings) handles conceptual questions like "how does login work."
- **BM25 / sparse** handles exact identifier matches, where dense embeddings are weak (specific function/variable names).
- Fuse the two (reciprocal rank fusion is a clean default), then apply a **cross-encoder reranker** on the merged candidates.
- The point isn't "hybrid because a blog said so" — it's that code has both conceptual and exact-symbol queries, and each retriever covers a gap the other leaves.

### 3. Evaluation harness — the crown jewel
Build a set of ~40–60 questions over the chosen repo, each with the known correct source location(s). Measure and record:
- **Retrieval recall@k** — did the correct chunk make it into the top-k?
- **Answer quality** — faithfulness / correctness, via LLM-as-judge or manual grading.

Then compare configurations and put the table in the README:

| Config | Recall@5 |
|---|---|
| Fixed-size chunking, dense only | … |
| AST chunking, dense only | … |
| AST chunking, hybrid | … |
| AST chunking, hybrid + rerank | … |

A single line like *"AST-aware chunking plus hybrid retrieval improved recall@5 from 61% to 88%"* says more than most RAG portfolios ever do.

## Suggested stack

- **Parsing:** tree-sitter (language-agnostic AST)
- **Embeddings:** a code-tuned embedding model (check what's current when you start — this space moves fast)
- **Vector store:** Qdrant, or pgvector to keep it lean
- **Sparse retrieval:** `rank_bm25`, or the database's full-text search
- **Reranker:** a cross-encoder model
- **Generation:** any capable LLM
- **Serving:** FastAPI + a minimal frontend
- **Deployment:** anywhere with a live, shareable link

## Scope

**MVP (aim here first):** one repo, one or two languages, the full pipeline end-to-end, plus an eval comparing at least (a) fixed-size vs AST chunking and (b) dense-only vs hybrid.

**Stretch goals (raise the ceiling):**
- **Agentic multi-hop retrieval** — e.g. answer "what breaks if I change this function" by first finding the definition, then finding callers.
- **Call-graph awareness** — surface definitions and usages as linked context.
- **Multi-repo** support.

## Suggested build order

1. **Ingestion + AST chunking** on one repo. Manually inspect the chunks — are functions intact, is metadata correct? Get this right before moving on.
2. **End-to-end thin slice:** dense retrieval + generation, so something works start to finish early.
3. **Build the eval set.** Do this early enough that every later change can be measured. This is the backbone.
4. **Add BM25 + hybrid fusion + reranker.** Measure the delta against the eval set at each step.
5. **API + minimal UI + deploy** with a live link.
6. **README** — the part recruiters actually read.

## README expectations

- One-paragraph problem statement and why RAG (vs long-context or fine-tuning).
- An architecture diagram.
- The metrics table (config vs. recall).
- Design decisions, tradeoffs, and a short "what I'd do differently at scale."
- Live demo link.

## Notes on the eval set (do not skip)

For each question, store: the question text, the question type, and the file(s) + line range(s) that contain the answer. Keep the set version-pinned to a specific commit of the target repo so line numbers stay valid. This file *is* the project's credibility — budget real time for it.
