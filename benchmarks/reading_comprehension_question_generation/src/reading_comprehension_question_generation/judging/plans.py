"""Turn a run's pairs into judge plans: one per pair and one per response (set)."""

from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from rubric_judge import JudgeItem, JudgePlan, plan_judgment

from reading_comprehension_question_generation.judging.errors import JudgingError
from reading_comprehension_question_generation.judging.inputs import JudgingInputs
from reading_comprehension_question_generation.pairs import PAIRS_FILENAME
from reading_comprehension_question_generation.prompts import (
    UnsupportedGradeError,
    judge_skill_mix,
    pair_range,
)

# For judge instructions. Changing any of these changes every call's fingerprint,
# so every pair and set is judged again.
CONTEXT_HEADER = "PASSAGE (the text the questions are about):"
PAIR_SUBJECT = (
    "a reading comprehension question and its answer key, "
    "written about the passage above"
)
SET_SUBJECT = (
    "a whole set of reading comprehension questions and their answer keys, "
    "written about the passage above"
)


class JudgeKind(StrEnum):
    """What a job judges: one question-answer pair, or a response's whole set of
    pairs."""

    PAIR = "pair"
    SET = "set"


@dataclass(frozen=True)
class JudgeJob:
    """One judgment to make: a plan plus the identity its rows and stored calls use."""

    kind: JudgeKind
    model: str
    benchmark_item_id: str
    pair_index: int | None  # None for a set
    pairs: list[dict[str, Any]]  # the one pair, or the whole set in pair_index order
    plan: JudgePlan


def _context_text(passage: str) -> str:
    """The judge's context: the header, then the passage exactly as stored."""
    return f"{CONTEXT_HEADER}\n{passage}"


def _answer_text(pair: dict[str, Any]) -> str:
    """One pair's answer(s): the single answer, or a bulleted list of alternatives
    when more than one is accepted."""
    answers = pair["answers"]
    if len(answers) == 1:
        return answers[0]
    bullets = "\n".join(f"- {answer}" for answer in answers)
    return f"(any one of the following is correct)\n{bullets}"


def _pair_text(pair: dict[str, Any]) -> str:
    """The text judged for one pair."""
    return f"Question: {pair['question']}\nAnswer: {_answer_text(pair)}"


def _set_text(pairs: list[dict[str, Any]]) -> str:
    """The text judged for a set: one block per pair, numbered by ``pair_index``.

    Numbering by ``pair_index`` to keep the numbers the same as in ``pairs.jsonl``.
    """
    return "\n\n".join(
        f"Question {pair['pair_index']}: {pair['question']}\n"
        f"Answer: {_answer_text(pair)}"
        for pair in pairs
    )


def _item_placeholders(item_id: str, inputs: JudgingInputs) -> dict[str, str]:
    """Placeholder values for one benchmark item.

    Derives ``{grade}``, ``{min_pairs}``, ``{max_pairs}``, and ``{skill_mix}``
    directly from ``prompts.PAIR_RANGES`` and ``prompts.JUDGE_SKILL_MIX`` — the
    per-grade tables that also drive the generation prompt (via ``SKILL_MIX``).
    One source module; the rubric cannot drift from the prompt.

    ``skill_mix`` substitutes the judge-facing description (what to check for),
    not the model-facing instruction (what to produce). The two wordings live
    side-by-side in ``prompts.py`` with an in-module assertion on matching
    grade keys.

    Raises ``JudgingError`` when the item lacks a grade or has a grade outside
    ``PAIR_RANGES``. ``no_pair_range`` items are filtered upstream, so either
    case reaching here means an upstream guard was bypassed; fail loudly
    rather than render raw ``{grade}`` tokens into the judge prompt.
    """
    grade = inputs.grades.get(item_id)
    if grade is None:
        raise JudgingError(
            f"benchmark item {item_id!r} has no grade; cannot render "
            "per-item placeholders. The items file must carry a 'grade' field."
        )
    try:
        min_pairs, max_pairs = pair_range(grade)
        mix = judge_skill_mix(grade)
    except UnsupportedGradeError as exc:
        raise JudgingError(
            f"benchmark item {item_id!r} has grade {grade!r} which is outside "
            f"PAIR_RANGES. {exc}"
        ) from exc
    return {
        "grade": str(grade),
        "min_pairs": str(min_pairs),
        "max_pairs": str(max_pairs),
        "skill_mix": mix,
    }


def build_judge_jobs(
    inputs: JudgingInputs,
) -> tuple[list[JudgeJob], list[dict[str, Any]]]:
    """Plan judge scoring so we have
      - one pair judgment per question-answer pair
      - one set judgment per response (set of question-answer pairs sharing ``model``
        and ``benchmark_item_id``)

    Returns a tuple of:
      - the planned judge jobs, sorted by model, item id, then the response's pairs
        in ``pair_index`` order -> re-runs of judgments will have the same order
      - the list of question-answer pairs whose passage is missing

    Per-item ``placeholders`` (``{grade}``, ``{min_pairs}``, ``{max_pairs}``,
    ``{skill_mix}``) come from ``prompts.PAIR_RANGES``/``SKILL_MIX`` via
    ``_item_placeholders`` and are handed to the engine so rubric criteria can
    reference them with ``{name}`` tokens. Tags, system prompt and max_tokens
    stay at rubric_judge's defaults.
    """
    # Group pairs by (model, benchmark_item_id) to plan judgments per response.
    responses: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for pair in inputs.pairs:
        responses[(pair["model"], pair["benchmark_item_id"])].append(pair)

    jobs: list[JudgeJob] = []
    passage_missing: list[dict[str, Any]] = []

    for (model, item_id), qa_pairs in sorted(
        responses.items(), key=lambda entry: (str(entry[0][0]), str(entry[0][1]))
    ):  # sorted by model, then item_id
        qa_pairs = sorted(qa_pairs, key=lambda pair: pair["pair_index"])
        indexes = [pair["pair_index"] for pair in qa_pairs]

        # check for pair index duplicates
        if len(set(indexes)) != len(indexes):
            raise JudgingError(
                f"{PAIRS_FILENAME}: model {model!r}, item {item_id!r} repeats a "
                f"pair_index: {indexes}"
            )

        # check if the passage for this benchmark item exists
        passage = inputs.passages.get(item_id)
        if passage is None:
            passage_missing.extend(qa_pairs)
            continue

        # build context for the passage
        context = _context_text(passage)
        placeholders = _item_placeholders(item_id, inputs)
        for pair in qa_pairs:
            # per-pair judgment
            plan = plan_judgment(
                JudgeItem(
                    text=_pair_text(pair),
                    context=context,
                    placeholders=placeholders,
                ),
                rubric=inputs.pair_rubric,
                subject=PAIR_SUBJECT,
            )
            jobs.append(
                JudgeJob(
                    JudgeKind.PAIR, model, item_id, pair["pair_index"], [pair], plan
                )
            )

        # per-set judgment
        set_plan = plan_judgment(
            JudgeItem(
                text=_set_text(qa_pairs),
                context=context,
                placeholders=placeholders,
            ),
            rubric=inputs.set_rubric,
            subject=SET_SUBJECT,
        )
        jobs.append(JudgeJob(JudgeKind.SET, model, item_id, None, qa_pairs, set_plan))

    return jobs, passage_missing
