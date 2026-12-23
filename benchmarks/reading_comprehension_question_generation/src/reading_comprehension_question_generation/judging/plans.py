"""Turn a run's pairs into judge plans: one per pair and one per response (set)."""

import os
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from rubric_judge import JudgeItem, JudgePlan, plan_judgment
from rubric_judge.plan import SectionPlan
from rubric_judge.rubric import Criterion, Section

from reading_comprehension_question_generation.judging.errors import JudgingError
from reading_comprehension_question_generation.judging.inputs import JudgingInputs
from reading_comprehension_question_generation.pairs import PAIRS_FILENAME
from reading_comprehension_question_generation.prompts import (
    UnsupportedGradeError,
    judge_skill_mix,
    pair_range,
)

# EXPERIMENTAL: when RCQG_JUDGE_SEES=1, pair criteria receive only the
# information the rubric's "Judge Sees" column declares, not the full
# text+question+answer bundle. Keeps the set rubric unchanged (all set
# criteria share one view in v0.3.2). Revert is: unset the env var; the
# flag itself is a few isolated branches so removing the feature is a
# single-commit revert.
# Env-only, no CLI flag: experimental knob we do not want to expose as a
# first-class option until the view mapping settles.
_JUDGE_SEES_ENV_VAR = "RCQG_JUDGE_SEES"
_TRUTHY = frozenset({"1", "true", "yes"})


def judge_sees_enabled() -> bool:
    """Whether per-criterion-view mode is active.

    Reads ``RCQG_JUDGE_SEES`` on every call so tests can toggle the flag
    with ``monkeypatch.setenv`` without reloading the module.
    """
    return os.environ.get(_JUDGE_SEES_ENV_VAR, "").lower() in _TRUTHY


# Per-criterion views from RCQG_Rubric_v0.3.2_short_for_UI.xlsx "Judge Sees".
# Token meanings at the PAIR level (what each pair criterion can see about the
# one pair being judged):
#   "text":     include the passage in the judge call's context
#   "question": include this pair's question
#   "answers":  include this pair's ``answers`` list (the full set of acceptable
#               alternatives — the Excel calls this "answer set")
# All set criteria in v0.3.2 share the one view {text, question} where
# "question" means every question in the response numbered in pair_index order
# (the Excel calls this "question set"). No set criterion needs answers, so
# there is no answers-at-set-level view.
# Subject sentences the engine writes into every judge prompt as
# "You are evaluating {subject}." Each subject must accurately describe
# what the specific call actually shows — adding a new view combination
# means adding both an ALLOWED_PAIR_VIEWS entry and a _PAIR_SUBJECTS entry.
_PAIR_SUBJECTS: dict[frozenset[str], str] = {
    frozenset({"text", "question", "answers"}): (
        "a reading comprehension question and its answer key, "
        "written about the passage above"
    ),
    frozenset({"text", "question"}): (
        "a reading comprehension question written about the passage above"
    ),
    frozenset({"question"}): "a reading comprehension question",
}
# The only pair-criterion views PAIR_VIEWS is allowed to use. Keep this small
# and deliberate: every entry needs a matching subject sentence and renders a
# specific slice of {text, question, answers} into the judge prompt.
ALLOWED_PAIR_VIEWS: frozenset[frozenset[str]] = frozenset(_PAIR_SUBJECTS)

PAIR_VIEWS: dict[str, frozenset[str]] = {
    "G1_text_not_sufficient": frozenset({"text", "question"}),
    "G2_question_guessable": frozenset({"text", "question"}),
    "G3_question_gives_away_answer": frozenset({"text", "question"}),
    "G4_question_premise_false": frozenset({"text", "question"}),
    "G5_key_incorrect": frozenset({"text", "question", "answers"}),
    "I1_skill_in_scope": frozenset({"text", "question"}),
    "I2a_one_focus": frozenset({"text", "question"}),
    "I2b_clear_referents": frozenset({"text", "question"}),
    "I2c_no_text_position_references": frozenset({"question"}),
    "I3_one_answer": frozenset({"text", "question"}),
    "I4_language": frozenset({"text", "question"}),
    "I5_oral_answer": frozenset({"text", "question", "answers"}),
    "I6_key_complete": frozenset({"text", "question", "answers"}),
    "I7_useful": frozenset({"text", "question"}),
    "I8_tone": frozenset({"text", "question"}),
}
# Default when a pair criterion id isn't in PAIR_VIEWS (preserves today's
# "send everything" behaviour so a new criterion doesn't silently narrow).
_PAIR_DEFAULT_VIEW = frozenset({"text", "question", "answers"})

# Fail fast on an invalid PAIR_VIEWS entry so a typo in the mapping is
# surfaced at import time, not mid-run.
_invalid_views = {
    cid: v for cid, v in PAIR_VIEWS.items() if v not in ALLOWED_PAIR_VIEWS
}
assert not _invalid_views, (
    f"PAIR_VIEWS contains unsupported view combinations: {_invalid_views}. "
    f"Allowed: {sorted(sorted(v) for v in ALLOWED_PAIR_VIEWS)}. "
    "To add a new combination, add it to _PAIR_SUBJECTS first."
)
assert _PAIR_DEFAULT_VIEW in ALLOWED_PAIR_VIEWS

# Context header and pair subject are stable; changing either changes every
# call's fingerprint. ``PAIR_SUBJECT`` is the full-view default; when
# RCQG_JUDGE_SEES is on, ``_plan_pair_with_views`` picks a view-specific
# subject from ``_PAIR_SUBJECTS`` instead (``_subject_for_pair_view``).
CONTEXT_HEADER = "PASSAGE (the text the questions are about):"
PAIR_SUBJECT = _PAIR_SUBJECTS[_PAIR_DEFAULT_VIEW]
# Set-side has only one view either way; when the flag is on we drop the
# "and their answer keys" clause so the subject sentence matches the prompt.
SET_SUBJECT_WITH_ANSWERS = (
    "a whole set of reading comprehension questions and their answer keys, "
    "written about the passage above"
)
SET_SUBJECT_WITHOUT_ANSWERS = (
    "a set of reading comprehension questions written about the passage above"
)


def set_subject() -> str:
    """Set-side subject sentence matching the current flag state."""
    return (
        SET_SUBJECT_WITHOUT_ANSWERS
        if judge_sees_enabled()
        else SET_SUBJECT_WITH_ANSWERS
    )


def _subject_for_pair_view(view: frozenset[str]) -> str:
    """Subject sentence matching the view this call renders.

    Raises ``JudgingError`` for any view outside ``ALLOWED_PAIR_VIEWS`` — add
    the combination to ``_PAIR_SUBJECTS`` first.
    """
    try:
        return _PAIR_SUBJECTS[view]
    except KeyError as exc:
        raise JudgingError(
            f"No subject sentence defined for pair view {sorted(view)}. "
            f"Allowed views: {sorted(sorted(v) for v in ALLOWED_PAIR_VIEWS)}. "
            "To add a new combination, update PAIR_VIEWS and _PAIR_SUBJECTS."
        ) from exc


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


def _set_text_questions_only(pairs: list[dict[str, Any]]) -> str:
    """The question set alone: one numbered question per line, no answers.

    Used when ``RCQG_JUDGE_SEES`` is on, since every v0.3.2 set criterion's
    view is "Text + question set" (no answers at the set level).
    """
    return "\n".join(
        f"Question {pair['pair_index']}: {pair['question']}" for pair in pairs
    )


def _pair_text_for_view(pair: dict[str, Any], view: frozenset[str]) -> str:
    """One pair rendered through a view spec: question and/or answers only.

    Every entry in ``ALLOWED_PAIR_VIEWS`` contains ``"question"``, so the
    returned text always starts with the pair's question. Add a view without
    ``"question"`` to ``_PAIR_SUBJECTS`` only after deciding what the prompt's
    "TEXT TO EVALUATE" block should contain instead.
    """
    assert "question" in view, f"view must include 'question'; got {sorted(view)}"
    parts = [f"Question: {pair['question']}"]
    if "answers" in view:
        parts.append(f"Answer: {_answer_text(pair)}")
    return "\n".join(parts)


def _merge_sub_plans(plans: list[JudgePlan], rubric_order: list[str]) -> JudgePlan:
    """Fold several single-view sub-plans into one JudgePlan in rubric order.

    Each sub-plan was built from a sub-rubric containing one criterion group
    for one view; their SectionPlans share one section name and differ only in
    which criteria (and so which call) they carry. The merged plan presents all
    criteria in ``rubric_order`` with their original per-view calls, so output
    row ordering and ``assemble_judgment`` behaviour match the flag-off path.

    ``item`` on the merged plan is provenance only (the plan's item isn't read
    at execution or score time); use the first sub-plan's.
    """
    if not plans:
        raise ValueError("_merge_sub_plans requires at least one sub-plan")
    first = plans[0]
    first_section = first.sections[0]

    # Flatten everything the sub-plans produced, then re-sort by rubric_order.
    by_id_criterion: dict[str, Criterion] = {}
    by_id_rendered: dict[str, Any] = {}
    by_id_calls: dict[str, list[Any]] = defaultdict(list)
    for p in plans:
        for s in p.sections:
            for c in s.criteria:
                by_id_criterion[c.id] = c
            by_id_rendered.update(s.rendered)
            for call in s.calls:
                # Each call carries the criterion_ids tuple it serves. With
                # ``call_per: question`` on v0.3 rubrics that is a single id.
                for cid in call.criterion_ids:
                    by_id_calls[cid].append(call)

    ordered_criteria = [by_id_criterion[cid] for cid in rubric_order]
    ordered_calls = [call for cid in rubric_order for call in by_id_calls.get(cid, [])]
    merged_section = SectionPlan(
        name=first_section.name,
        weight=first_section.weight,
        criteria=ordered_criteria,
        rendered={
            cid: by_id_rendered[cid] for cid in rubric_order if cid in by_id_rendered
        },
        applicable_ids=frozenset(c.id for c in ordered_criteria),
        gated_out=frozenset(),
        calls=ordered_calls,
        requires_justification=first_section.requires_justification,
    )
    return JudgePlan(
        item=first.item,
        rubric=first.rubric,
        sections=[merged_section],
        subject=first.subject,
    )


def _plan_pair_with_views(
    pair: dict[str, Any],
    rubric: dict[str, Section],
    passage: str,
    placeholders: dict[str, str],
) -> JudgePlan:
    """Plan a pair judgment where each criterion gets only its declared view.

    Groups the rubric's criteria by their PAIR_VIEWS entry (criteria sharing a
    view are judged in one sub-plan), then merges the sub-plans back into a
    single JudgePlan whose calls each saw only the view they asked for. Each
    sub-plan's subject matches its view (see ``_subject_for_pair_view``) so
    the engine's "You are evaluating {subject}" sentence does not claim an
    answer key or passage that this call omitted.
    """
    # Only one section is planned below. Refuse rubric with more than one section.
    if len(rubric) != 1:
        raise JudgingError(
            f"{_JUDGE_SEES_ENV_VAR} supports pair rubrics with exactly one "
            f"section; got {len(rubric)}: {list(rubric)}."
        )
    (section_name, section) = next(iter(rubric.items()))
    # Section-level calls are keyed by section name, so calls for different
    # views would share one key and overwrite each other's answers.
    if section.call_per != "question":
        raise JudgingError(
            f"{_JUDGE_SEES_ENV_VAR} requires pair rubric section "
            f"{section_name!r} to set 'call_per: question'; "
            f"got {section.call_per!r}."
        )
    rubric_order = [c.id for c in section.criteria]
    groups: dict[frozenset[str], list[Criterion]] = defaultdict(list)
    for crit in section.criteria:
        view = PAIR_VIEWS.get(crit.id, _PAIR_DEFAULT_VIEW)
        groups[view].append(crit)

    sub_plans: list[JudgePlan] = []
    for view, crits in groups.items():
        sub_section = section.model_copy(update={"criteria": crits})
        sub_rubric = {section_name: sub_section}
        item = JudgeItem(
            text=_pair_text_for_view(pair, view),
            context=_context_text(passage) if "text" in view else None,
            placeholders=placeholders,
        )
        sub_plans.append(
            plan_judgment(item, rubric=sub_rubric, subject=_subject_for_pair_view(view))
        )
    return _merge_sub_plans(sub_plans, rubric_order=rubric_order)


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
        # Read the flag once per item so a mid-build env change can't
        # produce a plan that mixes view and full-view calls.
        sees = judge_sees_enabled()
        for pair in qa_pairs:
            # per-pair judgment. When RCQG_JUDGE_SEES is on each criterion
            # receives only its declared view; otherwise every criterion gets
            # the full text+question+answer bundle as before.
            if sees:
                plan = _plan_pair_with_views(
                    pair,
                    rubric=inputs.pair_rubric,
                    passage=passage,
                    placeholders=placeholders,
                )
            else:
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

        # per-set judgment. When RCQG_JUDGE_SEES is on every set criterion
        # shares the one view {text, question set}, so the plan has one
        # uniform JudgeItem with questions-only text; no per-criterion split.
        set_text = _set_text_questions_only(qa_pairs) if sees else _set_text(qa_pairs)
        set_plan = plan_judgment(
            JudgeItem(
                text=set_text,
                context=context,
                placeholders=placeholders,
            ),
            rubric=inputs.set_rubric,
            subject=set_subject(),
        )
        jobs.append(JudgeJob(JudgeKind.SET, model, item_id, None, qa_pairs, set_plan))

    return jobs, passage_missing
