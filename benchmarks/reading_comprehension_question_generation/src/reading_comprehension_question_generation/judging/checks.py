"""Deterministic (non-LLM) checks that fold into the LLM judgment score.

Each check contributes one section to ``score_judgment`` via rubric_judge's
``extra_section_scorer`` hook. The check reads from ``pair_counts`` (and any
other normalized fields) attached to the stored judgment row, so a rescore of
a stored file reproduces the score without re-consulting the raw status data.
"""

from __future__ import annotations

from typing import Any

# One section per check, each scored 0-100 on the same scale as LLM sections.
# Weights are relative to the other sections of the same judgment; the default
# is deliberately less than 1.0 so a binary mechanical check does not dominate
# the LLM-judged sections.
PAIR_COUNT_SECTION_NAME = "MechanicalChecks:PairCount"
PAIR_COUNT_WEIGHT = 0.5


def pair_count_scorer(
    judgment: dict[str, Any],
) -> tuple[str, float | None, dict[str, Any]] | None:
    """Score "did the model produce a pair count within the requested range?".

    Reads ``judgment["pair_counts"] = {"min": int, "max": int, "extracted": int}``
    (attached in ``judging/run.py`` for set judgments only). Returns ``None`` for
    judgments that have no ``pair_counts`` field (so pair judgments and any
    legacy rows don't accidentally pick up a score for this section).
    """
    counts = judgment.get("pair_counts")
    if not counts:
        return None
    try:
        in_range = counts["min"] <= counts["extracted"] <= counts["max"]
    except (KeyError, TypeError):
        return None
    return (
        PAIR_COUNT_SECTION_NAME,
        100.0 if in_range else 0.0,
        {
            "weight": PAIR_COUNT_WEIGHT,
            "pair_counts": dict(counts),
            "in_range": in_range,
        },
    )


def pair_counts_for_status(status: dict[str, Any]) -> dict[str, int] | None:
    """Normalize a response_status row into ``{min, max, extracted}``.

    Handles both the current single-``requested_pairs`` schema (where min == max
    == requested) and the forthcoming ``min_pairs``/``max_pairs`` range schema.
    Returns ``None`` when the status lacks the fields needed to decide (for
    example a ``no_pair_range`` status on the new schema).
    """
    extracted = status.get("extracted_pairs")
    if extracted is None:
        return None
    if status.get("min_pairs") is not None and status.get("max_pairs") is not None:
        return {
            "min": int(status["min_pairs"]),
            "max": int(status["max_pairs"]),
            "extracted": int(extracted),
        }
    requested = status.get("requested_pairs")
    if requested is None:
        return None
    return {
        "min": int(requested),
        "max": int(requested),
        "extracted": int(extracted),
    }
