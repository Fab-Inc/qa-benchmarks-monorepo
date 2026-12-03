"""Write a judged run's files under ``judgments/<judge-model-key>/``.

Pair rows, set rows, the compacted call store, then ``judge_summary.json``. Every
file is sorted and carries no timestamps or per-run counters, so a rerun that
makes no new judge calls rewrites them byte for byte.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any

from reading_comprehension_question_generation.judging.inputs import JudgingInputs
from reading_comprehension_question_generation.judging.run import JudgingResult

PAIR_JUDGMENTS_FILENAME = "pair_judgments.jsonl"
SET_JUDGMENTS_FILENAME = "set_judgments.jsonl"
JUDGE_SUMMARY_FILENAME = "judge_summary.json"


def _write_text(path: Path, text: str) -> None:
    """UTF-8 with ``\\n`` line endings on every platform."""
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    """Write dict rows as JSONL, keeping non-ASCII text readable."""
    _write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def _pair_order(row: dict[str, Any]) -> tuple[str, str, int]:
    return (str(row["model"]), str(row["benchmark_item_id"]), row["pair_index"])


def _set_order(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row["model"]), str(row["benchmark_item_id"]))


def _mean_score(rows: list[dict[str, Any]]) -> tuple[float | None, int]:
    """Mean ``final_score`` over judgments with no failed sections and a score.

    Returns ``(mean, count)``; the mean is None when no judgment qualifies.

    TODO: Confirm whether and how we want to aggregate scores across different
    types of judgments (pair vs set) or failed sections.
    """
    scores = [
        row["final_score"]
        for row in rows
        if not row["failed_sections"] and row["final_score"] is not None
    ]
    return (sum(scores) / len(scores) if scores else None), len(scores)


def _model_summary(
    model: str,
    result: JudgingResult,
    inputs: JudgingInputs,
) -> dict[str, Any]:
    """One generation model's counts and mean scores."""
    pair_rows = [row for row in result.pair_rows if row["model"] == model]
    set_rows = [row for row in result.set_rows if row["model"] == model]

    # Count responses (qa pair sets) that had no question answer pairs
    # (these would have been not included in the plan)
    not_judged = Counter(
        status["parse_status"]
        for status in inputs.statuses
        if status["model"] == model and status["extracted_pairs"] == 0
    )
    missing = [pair for pair in result.passage_missing if pair["model"] == model]
    mean_pair, pairs_scored = _mean_score(pair_rows)
    mean_set, sets_scored = _mean_score(set_rows)

    return {
        "pairs_judged": len(pair_rows),
        "sets_judged": len(set_rows),
        "pair_judgments_with_failed_sections": sum(
            1 for row in pair_rows if row["failed_sections"]
        ),
        "set_judgments_with_failed_sections": sum(
            1 for row in set_rows if row["failed_sections"]
        ),
        "not_judged_by_status": dict(sorted(not_judged.items())),
        "passage_missing": {
            "pairs": len(missing),
            "responses": len({pair["benchmark_item_id"] for pair in missing}),
        },
        "mean_pair_score": mean_pair,
        "pairs_scored": pairs_scored,
        "mean_set_score": mean_set,
        "sets_scored": sets_scored,
    }


def build_judge_summary(result: JudgingResult, inputs: JudgingInputs) -> dict[str, Any]:
    """The ``judge_summary.json`` content: provenance, then per-model results.

    Models come from both the status rows and the pairs, so a model whose
    responses all had zero pairs still appears. No combined or ranked score.
    """
    run_ids = [row["run_id"] for row in inputs.statuses + inputs.pairs]
    models = sorted({str(row["model"]) for row in inputs.statuses + inputs.pairs})
    return {
        "run_id": run_ids[0] if run_ids else None,
        "judge_model": result.judge_model,
        "rubrics": inputs.rubrics,
        "items_file": inputs.items_check,
        "passage_missing": sorted(
            {str(pair["benchmark_item_id"]) for pair in result.passage_missing}
        ),
        "models": {model: _model_summary(model, result, inputs) for model in models},
    }


def write_judging_outputs(
    result: JudgingResult, inputs: JudgingInputs
) -> dict[str, Any]:
    """Write every judging file for ``result`` and return the summary.

    Order of saving:
    1. question-answer pair rows
    2. set rows
    3. the compacted judge call records (call store)
    4. the judge run summary
    """
    result.out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(
        sorted(result.pair_rows, key=_pair_order),
        result.out_dir / PAIR_JUDGMENTS_FILENAME,
    )
    _write_jsonl(
        sorted(result.set_rows, key=_set_order),
        result.out_dir / SET_JUDGMENTS_FILENAME,
    )
    result.store.compact()
    summary = build_judge_summary(result, inputs)
    _write_text(
        result.out_dir / JUDGE_SUMMARY_FILENAME,
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
    )
    return summary
