import inspect

import pytest
from phonics_benchmark.config import ConfigError
from reading_comprehension_question_generation.prompts import (
    DEFAULT_PROMPT_NAME,
    UnsupportedGradeError,
    build_generation_prompt,
    prompt_for_item,
    skill_mix,
)


def test_prompt_holds_the_passage_language_grade_and_a_json_array_instruction() -> None:
    passage = 'Tom said "go" and {x} {0} {{y}} [1] \\ end.'

    prompt = build_generation_prompt(DEFAULT_PROMPT_NAME, passage, "English", 3)

    assert prompt.endswith(passage)
    flat = " ".join(prompt.split())  # line breaks in the template do not matter
    # The use: the child reads, then the teacher asks aloud and the child answers aloud.
    assert "helping a teacher check whether early primary learners" in flat
    assert "asks the questions out loud and the child answers out loud" in flat
    # One sentence states the language and the grade (as the number 3) and asks for
    # the questions and answers in that language; no separate Language/Grade lines.
    assert (
        "The passage is in English and is for grade 3 learners; "
        "write the questions and the answers in English." in flat
    )
    # Three kinds of question, told not to write the kind in the output.
    assert "Stated in the passage." in flat
    assert "Joining two ideas." in flat
    assert "Working it out." in flat
    assert "Do not write the kind in your output" in flat
    # Question rules (spoken, stands alone) and the answer key; no first-person rule.
    assert "sounds natural when spoken aloud" in flat
    assert "Each question must make sense on its own" in flat
    assert "first-person" not in flat
    assert "correct answer as a child might say it aloud" in flat
    assert not [
        ln for ln in prompt.splitlines() if ln.startswith(("Language", "Grade"))
    ]
    assert "JSON array" in prompt
    assert '{"question": "...", "answers": ["...", "..."]}' in prompt
    assert '"answer":' not in prompt  # the old single-answer shape is gone


def test_prompt_renders_a_kiswahili_passage_in_the_item_language() -> None:
    passage = "Pili aliona paka mdogo karibu na mti."

    prompt = build_generation_prompt(DEFAULT_PROMPT_NAME, passage, "Kiswahili", 4)

    assert prompt.endswith(passage)
    assert "is in Kiswahili and is for grade 4 learners" in prompt
    assert "answers in Kiswahili." in prompt
    assert "English" not in prompt


def test_only_the_passage_language_and_grade_reach_the_prompt() -> None:
    assert list(inspect.signature(build_generation_prompt).parameters) == [
        "prompt_name",
        "text",
        "language",
        "grade",
    ]
    item = {
        "benchmark_item_id": "A-1",
        "text_content": "Passage.",
        "language": "English",
        "source": "SECRET-SOURCE",
        "text_title": "SECRET-TITLE",
        "grade": 3,
    }

    prompt = prompt_for_item(DEFAULT_PROMPT_NAME, item, "english")

    for secret in ("SECRET-SOURCE", "SECRET-TITLE", "A-1"):
        assert secret not in prompt
    changed = {**item, "source": "other", "text_title": "other"}
    assert prompt_for_item(DEFAULT_PROMPT_NAME, changed, "swahili") == prompt
    assert prompt == build_generation_prompt(
        DEFAULT_PROMPT_NAME, "Passage.", "English", 3
    )
    # The item's own grade is what the prompt shows, as a number.
    assert "grade 3 learners" in prompt
    assert "grade 1 learners" in prompt_for_item(
        DEFAULT_PROMPT_NAME, {**item, "grade": 1}, "english"
    )


@pytest.mark.parametrize(
    ("grade", "low", "high"), [(1, 2, 3), (4, 4, 6)], ids=["grade_1", "grade_4"]
)
def test_prompt_states_the_grades_pair_range_and_the_count_is_not_an_argument(
    grade: int, low: int, high: int
) -> None:
    prompt = build_generation_prompt(DEFAULT_PROMPT_NAME, "Passage.", "English", grade)

    # The range is stated as a range, in the task sentence and the output format.
    assert f"between {low} and {high} question and answer pairs" in prompt
    assert f"between {low} and {high} objects" in prompt
    assert "exactly" not in prompt
    for function in (build_generation_prompt, prompt_for_item):
        names = list(inspect.signature(function).parameters)
        assert not [n for n in names if "pair" in n or "num" in n or "count" in n]


def test_a_grade_with_no_pair_range_is_an_error_naming_the_grade() -> None:
    # Only grades 1 to 4 have a range; nothing is rendered with a guessed one.
    with pytest.raises(UnsupportedGradeError, match="grade 5"):
        build_generation_prompt(DEFAULT_PROMPT_NAME, "Passage.", "English", 5)


def test_skill_mix_with_no_entry_is_an_error_naming_the_grade() -> None:
    with pytest.raises(UnsupportedGradeError, match="grade 5"):
        skill_mix(5)


def test_an_unknown_prompt_name_is_an_error() -> None:
    with pytest.raises(ConfigError, match="Unknown prompt 'bogus'"):
        build_generation_prompt("bogus", "Passage.", "English", 3)


def test_a_template_needing_an_unsupplied_field_is_an_error(monkeypatch) -> None:
    import reading_comprehension_question_generation.prompts as prompts_module

    monkeypatch.setattr(
        prompts_module,
        "_load_prompts",
        lambda: {DEFAULT_PROMPT_NAME: "{bogus_field}"},
    )

    with pytest.raises(ConfigError, match="needs field 'bogus_field'"):
        build_generation_prompt(DEFAULT_PROMPT_NAME, "Passage.", "English", 3)
