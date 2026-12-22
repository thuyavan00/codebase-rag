"""Command-line entry point.

Grows one subcommand per pipeline stage. Right now: `ingest` and `inspect`.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from codebase_rag.config import (
    CHUNKS_PATH,
    EVAL_REPORTS_DIR,
    FLASK_DIR,
    FLASK_EVALSET_PATH,
    default_model,
    QDRANT_COLLECTION,
)
from codebase_rag.ingest import ingest_repo, read_chunks, write_chunks

app = typer.Typer(help="Codebase RAG — AST-aware, hybrid, evaluated code Q&A.", no_args_is_help=True)
console = Console()


@app.command()
def ingest(
    repo: Path = typer.Option(FLASK_DIR, help="Repo root to ingest."),
    out: Path = typer.Option(CHUNKS_PATH, help="Output JSONL path."),
    strategy: str = typer.Option("ast", help="Chunking strategy: ast | fixed."),
) -> None:
    """Walk REPO, chunk every source file (ast or fixed-size), write chunks to OUT."""
    if not repo.exists():
        console.print(f"[red]Repo not found:[/] {repo}")
        raise typer.Exit(1)
    n = write_chunks(ingest_repo(repo, strategy=strategy), out)
    console.print(f"[green]Wrote {n} chunks[/] ({strategy}) from {repo} -> {out}")


@app.command()
def inspect(
    chunks_path: Path = typer.Option(CHUNKS_PATH, "--chunks", help="Chunks JSONL to inspect."),
    show: int = typer.Option(0, help="Print the first N chunks in full."),
    symbol: str = typer.Option("", help="Print chunks whose symbol contains this string."),
) -> None:
    """Summarize a chunk set and optionally print individual chunks."""
    if not chunks_path.exists():
        console.print(f"[red]No chunks at[/] {chunks_path} — run `crag ingest` first.")
        raise typer.Exit(1)
    chunks = read_chunks(chunks_path)

    by_kind = Counter(c.kind for c in chunks)
    by_lang = Counter(c.language for c in chunks)
    n_split = sum(1 for c in chunks if c.part_of)
    line_counts = sorted(c.n_lines for c in chunks)

    table = Table(title=f"{len(chunks)} chunks from {chunks_path.name}")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("files", str(len({c.file_path for c in chunks})))
    for kind, n in by_kind.most_common():
        table.add_row(f"kind={kind}", str(n))
    for lang, n in by_lang.most_common():
        table.add_row(f"lang={lang}", str(n))
    table.add_row("split (multi-part)", str(n_split))
    if line_counts:
        mid = line_counts[len(line_counts) // 2]
        table.add_row("median lines/chunk", str(mid))
        table.add_row("max lines/chunk", str(line_counts[-1]))
    console.print(table)

    if symbol:
        matches = [c for c in chunks if c.symbol and symbol in c.symbol]
        console.print(f"\n[bold]{len(matches)} chunks matching symbol ~ {symbol!r}[/]")
        for c in matches[:20]:
            _print_chunk(c)

    for c in chunks[:show]:
        _print_chunk(c)


@app.command()
def index(
    chunks_path: Path = typer.Option(CHUNKS_PATH, "--chunks", help="Chunks JSONL to index."),
    collection: str = typer.Option(QDRANT_COLLECTION, "--collection", help="Qdrant collection."),
) -> None:
    """Embed chunks and (re)build a Qdrant collection."""
    if not chunks_path.exists():
        console.print(f"[red]No chunks at[/] {chunks_path} — run `crag ingest` first.")
        raise typer.Exit(1)
    from codebase_rag.index import build_index  # lazy: pulls in torch

    chunks = read_chunks(chunks_path)
    with console.status(f"Embedding + indexing {len(chunks)} chunks -> {collection}..."):
        n = build_index(chunks, collection=collection)
    console.print(f"[green]Indexed {n} chunks[/] into '{collection}'.")


@app.command()
def search(
    query: str = typer.Argument(..., help="Query text."),
    k: int = typer.Option(5, "-k", "--k", help="Top-k chunks to return."),
) -> None:
    """Dense-retrieve the top-k chunks for a query (no generation)."""
    from codebase_rag.retrieve import DenseRetriever

    results = DenseRetriever().search(query, k=k)
    for i, r in enumerate(results, 1):
        console.rule(f"[cyan]#{i}[/] score={r.score:.3f}  {r.citation}")
        console.print(r.chunk.text[:400] + ("…" if len(r.chunk.text) > 400 else ""))


@app.command()
def ask(
    question: str = typer.Argument(..., help="Natural-language question about the codebase."),
    k: int = typer.Option(5, "-k", "--k", help="Chunks to retrieve as context."),
    model: str = typer.Option(
        "", help="Generation model (default: CRAG_OLLAMA_MODEL, or CRAG_LLM_MODEL with the openai provider)."
    ),
) -> None:
    """Retrieve context and generate a cited answer (end-to-end)."""
    from codebase_rag.generate import generate_answer
    from codebase_rag.retrieve import DenseRetriever

    with console.status("Retrieving..."):
        results = DenseRetriever().search(question, k=k)
    model = model or default_model()
    with console.status(f"Generating with {model}..."):
        answer = generate_answer(question, results, model=model)

    console.print(f"\n[bold green]Answer[/] [dim]({answer.model})[/]\n")
    console.print(answer.text)
    console.print("\n[bold]Sources retrieved:[/]")
    for i, r in enumerate(answer.used, 1):
        console.print(f"  [{i}] [cyan]{r.citation}[/]  [dim]score={r.score:.3f}[/]")


@app.command(name="eval-build")
def eval_build(
    chunks_path: Path = typer.Option(CHUNKS_PATH, "--chunks", help="Chunks JSONL."),
    out: Path = typer.Option(FLASK_EVALSET_PATH, help="Eval set JSON output."),
) -> None:
    """Resolve authored questions to line spans and write the pinned eval set."""
    from codebase_rag.eval.build import build_and_write

    chunks = read_chunks(chunks_path)
    es = build_and_write(chunks, out)
    from collections import Counter

    by_type = Counter(q.type for q in es.questions)
    console.print(
        f"[green]Built {len(es.questions)} questions[/] -> {out} "
        f"(pinned to {es.commit[:12]})"
    )
    console.print("  " + "  ".join(f"{t}={n}" for t, n in by_type.most_common()))


@app.command(name="eval")
def evaluate(
    retriever: str = typer.Option(
        "dense", "--retriever", "-r", help="Config: dense | bm25 | hybrid | rerank."
    ),
    evalset_path: Path = typer.Option(FLASK_EVALSET_PATH, "--evalset", help="Eval set JSON."),
    ks: str = typer.Option("1,3,5,10", help="Comma-separated k values."),
) -> None:
    """Run retrieval evaluation for a config and print recall@k."""
    from codebase_rag.eval import load_evalset, run_eval
    from codebase_rag.retrievers import CONFIG_LABELS, build_retriever

    k_list = [int(x) for x in ks.split(",")]
    config_name = CONFIG_LABELS.get(retriever, retriever)
    evalset = load_evalset(evalset_path)
    with console.status(f"Building '{retriever}' retriever + evaluating {len(evalset.questions)}..."):
        report = run_eval(evalset, build_retriever(retriever), config=config_name, ks=k_list)

    table = Table(title=f"Retrieval eval — {report.config}  (n={report.n_questions})")
    table.add_column("metric")
    for k in report.ks:
        table.add_column(f"@{k}", justify="right")
    table.add_row("hit rate (overlap)", *[f"{report.hit_at_k[k]:.1%}" for k in report.ks])
    table.add_row("contain rate (strict)", *[f"{report.contain_at_k[k]:.1%}" for k in report.ks])
    table.add_row("span recall", *[f"{report.span_recall_at_k[k]:.1%}" for k in report.ks])
    console.print(table)

    by_type = Table(title="hit rate by question type")
    by_type.add_column("type")
    for k in report.ks:
        by_type.add_column(f"@{k}", justify="right")
    for qtype, kmap in sorted(report.hit_at_k_by_type.items()):
        by_type.add_row(qtype, *[f"{kmap[k]:.1%}" for k in report.ks])
    console.print(by_type)

    EVAL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = report.config.lower().replace(",", "").replace(" ", "-").replace("+", "")
    out = EVAL_REPORTS_DIR / f"{slug}.json"
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"[dim]Report saved -> {out}[/]")


@app.command(name="eval-table")
def eval_table(
    evalset_path: Path = typer.Option(FLASK_EVALSET_PATH, "--evalset", help="Eval set JSON."),
    out: Path = typer.Option(EVAL_REPORTS_DIR / "comparison.md", help="Markdown output."),
) -> None:
    """Run the full config matrix and write the README comparison table."""
    from codebase_rag.eval import load_evalset
    from codebase_rag.eval.table import run_matrix, to_markdown

    evalset = load_evalset(evalset_path)
    with console.status("Running config matrix (this loads several models)..."):
        reports = run_matrix(evalset)
    md = to_markdown(reports)
    console.print(md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        f"# Retrieval eval — {evalset.repo} @ {evalset.commit[:12]} "
        f"(n={len(evalset.questions)})\n\n{md}\n",
        encoding="utf-8",
    )
    console.print(f"\n[dim]Saved -> {out}[/]")


def _print_chunk(c) -> None:  # noqa: ANN001 - Chunk, kept loose to avoid import cycle noise
    part = f" [part {c.part + 1}/{c.part_of}]" if c.part_of else ""
    console.rule(f"[cyan]{c.symbol or c.kind}[/] {c.file_path}:{c.start_line}-{c.end_line}{part}")
    console.print(c.text)


if __name__ == "__main__":
    app()
