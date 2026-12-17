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
    if counts is None:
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

    Returns ``None`` when the status lacks the fields needed to decide (for
    example a ``no_pair_range`` status whose ``min_pairs`` / ``max_pairs`` are
    ``None``).
    """
    extracted = status.get("extracted_pairs")
    min_pairs = status.get("min_pairs")
    max_pairs = status.get("max_pairs")
    if extracted is None or min_pairs is None or max_pairs is None:
        return None
    return {
        "min": int(min_pairs),
        "max": int(max_pairs),
        "extracted": int(extracted),
    }
