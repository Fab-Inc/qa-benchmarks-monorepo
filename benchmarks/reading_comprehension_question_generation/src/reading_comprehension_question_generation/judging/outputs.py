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
from reading_comprehension_question_generation.judging.plans import (
    _PAIR_DEFAULT_VIEW,
    PAIR_VIEWS,
)
from reading_comprehension_question_generation.judging.run import JudgingResult

PAIR_JUDGMENTS_FILENAME = "pair_judgments.jsonl"
SET_JUDGMENTS_FILENAME = "set_judgments.jsonl"
JUDGE_SUMMARY_FILENAME = "judge_summary.json"

# Why a benchmark item has no score. `_benchmark_item_scores` checks them in the
# order of its rules; a response whose generation call failed has nothing to judge.
UNSCORED_CALL_ERROR = "call_error"
UNSCORED_NO_PAIR_RANGE = "no_pair_range"
UNSCORED_NOT_JUDGED = "not_judged"
UNSCORED_FAILED = "failed"

# The response_status.jsonl parse_status written when the generation call failed,
# or when the item has no pair range (not in the items file, or an unsupported
# grade). Neither is the model's fault, so neither scores 0.0.
CALL_ERROR_STATUS = "call_error"
NO_PAIR_RANGE_STATUS = "no_pair_range"

# Weights for aggregated pair scores and set score.
# NOTE: we might end up with another aggregation logic than weighted average.
PAIR_SCORE_WEIGHT = 0.5
SET_SCORE_WEIGHT = 0.5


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


def _is_scored(row: dict[str, Any]) -> bool:
    """A judgment counts as scored when no section failed and it has a score."""
    return not row["failed_sections"] and row["final_score"] is not None


def _mean_score(rows: list[dict[str, Any]]) -> tuple[float | None, int]:
    """Mean ``final_score`` over judgments with no failed sections and a score.

    Returns ``(mean, count)``; the mean is None when no judgment qualifies.
    """
    scores = [row["final_score"] for row in rows if _is_scored(row)]
    return (sum(scores) / len(scores) if scores else None), len(scores)


def _benchmark_item_scores(
    statuses: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    set_rows: list[dict[str, Any]],
) -> tuple[dict[str, float | None], Counter[str]]:
    """Score each of one model's responses from its pair and set judgments.

    Placeholder scoring logic:
                            sum(pair scores)
    item score = 0.5 * -------------------------- + 0.5 * set score
                         max(min_pairs, extracted)

    so pairs below the grade's minimum that were never extracted count as 0 and the
    score stays within 0-100.
    The first rule that applies decides the item:

    1. no pairs extracted because the generation call failed: unscored
       (``call_error``), since there is no answer to judge;
    2. no pairs extracted because the item has no pair range (not in the items
       file, or an unsupported grade): unscored (``no_pair_range``), since there
       is no honest range to have judged it against;
    3. no pairs extracted for any other reason (``parse_failed``, ``no_pairs``):
       ``0.0``, the model's loss, just as a missing pair counts as 0;
    4. not every pair (or the set) judged, which covers a missing passage:
       unscored (``not_judged``);
    5. any judgment with failed sections or no score: unscored (``failed``), so a
       judge failure never reads as a low score;
    6. otherwise the formula above.

    Unscored items are ``None`` and counted under their reason. Assumes one status
    row per ``(model, benchmark_item_id)``, which ``load_judging_inputs`` enforces.
    Returns ``(scores by item id, sorted by id; unscored counts by reason)``.
    """
    pairs_by_item: dict[str, list[dict[str, Any]]] = {}
    for row in pair_rows:
        pairs_by_item.setdefault(str(row["benchmark_item_id"]), []).append(row)
    set_by_item = {str(row["benchmark_item_id"]): row for row in set_rows}

    scores: dict[str, float | None] = {}
    unscored: Counter[str] = Counter()
    for status in statuses:  # iterate through benchmark item statuses
        item_id = str(status["benchmark_item_id"])
        min_pairs, extracted = status["min_pairs"], status["extracted_pairs"]
        pairs = pairs_by_item.get(item_id, [])
        set_row = set_by_item.get(item_id)

        # Rules 1-3 use the same extracted == 0 test that keeps a response away
        # from the judge, so every zero-pair response meets exactly one.
        if extracted == 0 and status["parse_status"] not in (
            CALL_ERROR_STATUS,
            NO_PAIR_RANGE_STATUS,
        ):
            scores[item_id] = 0.0
            continue

        reason = None
        if extracted == 0:
            reason = (
                UNSCORED_CALL_ERROR
                if status["parse_status"] == CALL_ERROR_STATUS
                else UNSCORED_NO_PAIR_RANGE
            )
        elif len(pairs) != extracted or set_row is None:
            reason = UNSCORED_NOT_JUDGED
        elif not all(_is_scored(row) for row in [*pairs, set_row]):
            reason = UNSCORED_FAILED

        if reason is None:
            pair_sum = sum(row["final_score"] for row in pairs)
            # extracted > 0 here, so the divisor is never 0.
            scores[item_id] = (
                PAIR_SCORE_WEIGHT * pair_sum / max(min_pairs, extracted)
                + SET_SCORE_WEIGHT * set_row["final_score"]
            )
        else:
            scores[item_id] = None
            unscored[reason] += 1
    return dict(sorted(scores.items())), unscored


def _benchmark_score(item_scores: dict[str, float | None]) -> float | None:
    """Mean of the scored benchmark items, ``0.0`` scores included.

    Unscored items are left out rather than counted as 0: a judge failure, missing
    passage or failed generation call says nothing about the model's questions.
    None when no item is scored, since 0 would read as scoring 0 on every item.
    Sums in the order of ``item_scores`` (sorted by id) without rounding, so a
    rerun writes the same bytes.
    """
    scored = [score for score in item_scores.values() if score is not None]
    return sum(scored) / len(scored) if scored else None


def _model_summary(
    model: str,
    result: JudgingResult,
    inputs: JudgingInputs,
) -> dict[str, Any]:
    """One generation model's counts, mean scores and benchmark item scores."""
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

    # TODO: identify metrics we want to report in the judgment summary
    # e.g. mean across all pairs, or mean across all set judgments might not be
    # insightful
    mean_pair, pairs_scored = _mean_score(pair_rows)
    mean_set, sets_scored = _mean_score(set_rows)
    item_scores, unscored = _benchmark_item_scores(
        statuses=[status for status in inputs.statuses if status["model"] == model],
        pair_rows=pair_rows,
        set_rows=set_rows,
    )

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
        # benchmark_score is the only per-model aggregate of the item scores; the
        # two counts beside it show how many items it covers and why the rest
        # were left out.
        "benchmark_item_scores": item_scores,
        "benchmark_score": _benchmark_score(item_scores),
        "benchmark_items_scored": sum(
            1 for score in item_scores.values() if score is not None
        ),
        "benchmark_items_unscored_by_reason": dict(sorted(unscored.items())),
    }


def build_judge_summary(result: JudgingResult, inputs: JudgingInputs) -> dict[str, Any]:
    """The ``judge_summary.json`` content: provenance, then per-model results.

    Models come from both the status rows and the pairs, so a model whose
    responses all had zero pairs still appears. Models are keyed in name order and
    nothing ranks them.
    """
    # load_judging_inputs guarantees pairs.jsonl and response_status.jsonl share
    # one run_id, so any row's value stands for the whole run.
    rows = inputs.statuses + inputs.pairs
    models = sorted({str(row["model"]) for row in rows})

    # Record what each criterion saw so a reader of the summary can tell
    # whether a verdict came from the full-bundle or narrowed-view prompt.
    full_view = sorted(_PAIR_DEFAULT_VIEW)
    pair_criteria = [c for s in inputs.pair_rubric.values() for c in s.criteria]
    set_view = (
        ["question", "text"] if inputs.judge_sees else ["answers", "question", "text"]
    )
    view_config = {
        "judge_sees": inputs.judge_sees,
        "pair_views": {
            c.id: (
                sorted(PAIR_VIEWS.get(c.id, _PAIR_DEFAULT_VIEW))
                if inputs.judge_sees
                else full_view
            )
            for c in pair_criteria
        },
        "set_view": set_view,
    }

    return {
        "run_id": rows[0]["run_id"] if rows else None,
        "judge_model": result.judge_model,
        "view_config": view_config,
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
    1. question-answer pair judgements
    2. set judgments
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
