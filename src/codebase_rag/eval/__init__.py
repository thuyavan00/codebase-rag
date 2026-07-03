from codebase_rag.eval.harness import EvalReport, run_eval
from codebase_rag.eval.schema import EvalQuestion, EvalSet, GoldSpan

__all__ = ["EvalReport", "EvalQuestion", "EvalSet", "GoldSpan", "run_eval"]


def load_evalset(path) -> EvalSet:
    from pathlib import Path

    return EvalSet.model_validate_json(Path(path).read_text(encoding="utf-8"))
