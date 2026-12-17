"""Prompt rendering for the reading comprehension question generation benchmark."""

from collections.abc import Mapping
from functools import cache
from importlib.resources import files
from typing import Any

import yaml
from phonics_benchmark.config import ConfigError

PACKAGE = "reading_comprehension_question_generation"
PROMPTS_FILENAME = "prompts.yaml"
DEFAULT_PROMPT_NAME = "question_generation"

# How many question and answer pairs a response is asked for, by the text's grade, as
# inclusive (minimum, maximum) bounds. This is the single source: the prompt renderer,
# the item-building grade check, the parser, and extraction all read it. It is
# deliberately not a run option, config key, or function argument; a range follows only
# from the grade, and changing one is a code change.
PAIR_RANGES: dict[int, tuple[int, int]] = {
    1: (2, 3),
    2: (3, 4),
    3: (3, 5),
    4: (4, 6),
}
SKILL_MIX = {
    1: (
        "Most questions should be stated in the passage. You may add one question that "
        "joins two ideas, but only if the two sentences are close together. Do not ask "
        "questions that need the child to work something out."
    ),
    2: (
        "Include at least one question that joins two ideas. The other questions can "
        "be stated in the passage."
    ),
    3: (
        "Include at least two questions that join two ideas, and at least one question "
        "that needs working out. Ask the working-out question only if the passage "
        "gives clear clues; if it does not, ask another question that joins two ideas "
        "instead. The other questions can be stated in the passage."
    ),
    4: (
        "Include at least two questions that join two ideas, and at least one question "
        "that needs working out. Ask the working-out question only if the passage "
        "gives clear clues; if it does not, ask another question that joins two ideas "
        "instead. The other questions can be stated in the passage."
    ),
}
# The judge's view of the same per-grade skill-mix target. ``SKILL_MIX`` tells the
# model what to produce in imperative language; ``JUDGE_SKILL_MIX`` describes the
# pattern the judge is checking for. Keys must match ``SKILL_MIX``; see the
# JUDGE_SKILL_MIX_KEYS_MATCH test below (and ``skill_mix``/``judge_skill_mix`` both
# raise the same ``UnsupportedGradeError`` for grades outside the supported set).
JUDGE_SKILL_MIX = {
    1: (
        "Mostly literal; one text-connecting question is allowed if the two sentences "
        "it joins are close together."
    ),
    2: "At least one text-connecting question.",
    3: (
        "At least two text-connecting questions; at least one gap-filling question "
        "where the text gives clear clues."
    ),
    4: (
        "At least two text-connecting questions; at least one gap-filling question "
        "where the text gives clear clues."
    ),
}
assert set(JUDGE_SKILL_MIX) == set(SKILL_MIX), (
    "JUDGE_SKILL_MIX keys must match SKILL_MIX keys"
)


class UnsupportedGradeError(ValueError):
    """Raised when a grade has no pair range (only grades 1 to 4 are supported)."""


def pair_range(grade: int) -> tuple[int, int]:
    """Return the inclusive (minimum, maximum) pair count for ``grade``.

    Raises ``UnsupportedGradeError`` naming the grade for anything outside 1 to 4,
    rather than guessing a range.
    """
    try:
        return PAIR_RANGES[grade]
    except (KeyError, TypeError):
        supported = ", ".join(str(g) for g in PAIR_RANGES)
        raise UnsupportedGradeError(
            f"No pair range for grade {grade!r}; supported grades: {supported}"
        ) from None


def skill_mix(grade: int) -> str:
    """Return the per-grade question-mix instruction for ``grade``.

    Keyed like ``PAIR_RANGES`` and raises the same ``UnsupportedGradeError`` naming the
    grade for anything outside 1 to 4.
    """
    try:
        return SKILL_MIX[grade]
    except (KeyError, TypeError):
        supported = ", ".join(str(g) for g in SKILL_MIX)
        raise UnsupportedGradeError(
            f"No skill mix for grade {grade!r}; supported grades: {supported}"
        ) from None


def judge_skill_mix(grade: int) -> str:
    """Return the judge-facing per-grade skill-mix description for ``grade``.

    The judge needs a declarative description of the expected pattern (what to
    look for), not the imperative instruction shown to the model. Same grade
    keys as ``skill_mix``; raises ``UnsupportedGradeError`` for anything
    outside the supported set.
    """
    try:
        return JUDGE_SKILL_MIX[grade]
    except (KeyError, TypeError):
        supported = ", ".join(str(g) for g in JUDGE_SKILL_MIX)
        raise UnsupportedGradeError(
            f"No judge skill mix for grade {grade!r}; supported grades: {supported}"
        ) from None


@cache
def _load_prompts() -> dict[str, str]:
    """Load and cache the packaged prompt templates."""
    text = files(PACKAGE).joinpath(PROMPTS_FILENAME).read_text(encoding="utf-8")
    return yaml.safe_load(text)


def build_generation_prompt(
    prompt_name: str, text: str, language: str, grade: int
) -> str:
    """Render the named prompt from the passage, the language name, and the grade.

    The signature is deliberately just these values: nothing else about a text (title,
    source, and so on) can reach the prompt. The grade is shown as the number, and the
    range of pairs asked for comes from ``pair_range(grade)``; a grade outside 1 to 4
    raises ``UnsupportedGradeError`` before anything is rendered.
    """
    min_pairs, max_pairs = pair_range(grade)
    mix = skill_mix(grade)
    prompts = _load_prompts()
    try:
        template = prompts[prompt_name]
    except KeyError:
        raise ConfigError(
            f"Unknown prompt '{prompt_name}'; available: {sorted(prompts)}"
        ) from None
    try:
        return template.format(
            text=text,
            language=language,
            grade=grade,
            min_pairs=min_pairs,
            max_pairs=max_pairs,
            skill_mix=mix,
        )
    except KeyError as exc:
        # A template that asks for a placeholder this renderer does not supply.
        raise ConfigError(
            f"Prompt '{prompt_name}' needs field {exc} that was not supplied"
        ) from exc


def prompt_for_item(
    prompt_name: str,
    item: Mapping[str, Any],
    language: str,
) -> str:
    """Render the prompt for one item; the harness's ``prompt_builder``.

    The harness passes the run config's language, which is one value for the whole run.
    The prompt needs each item's own language name, so it is read from the item, along
    with the passage and the grade.
    """
    return build_generation_prompt(
        prompt_name, item["text_content"], item["language"], item["grade"]
    )
