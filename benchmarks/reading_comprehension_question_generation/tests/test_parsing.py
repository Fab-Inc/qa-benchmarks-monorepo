import json

import pytest
from reading_comprehension_question_generation.parsing import parse_qa_pairs


def _pairs(n: int) -> list[dict]:
    return [{"question": f"Q{i}?", "answers": [f"A{i}"]} for i in range(1, n + 1)]


def test_a_clean_array_at_the_lower_bound_of_the_range_is_ok() -> None:
    # 3 is the minimum of the range 3 to 5, and the bounds are inclusive.
    pairs, status = parse_qa_pairs(json.dumps(_pairs(3)), 3, 5)

    assert status == "ok"
    assert [(p.question, p.answers) for p in pairs] == [
        ("Q1?", ["A1"]),
        ("Q2?", ["A2"]),
        ("Q3?", ["A3"]),
    ]


@pytest.mark.parametrize(
    "trailer",
    ["\n```\nHope this helps.", "\n```\nSee note [1]."],
    ids=["trailing_text", "trailing_footnote_array"],
)
def test_preamble_code_fence_and_trailing_text_are_skipped(trailer: str) -> None:
    # A trailing "[1]" is itself a valid JSON array but holds no pair, so it must not
    # hide the real pairs (the design's "last array that holds a valid pair").
    response = (
        "Here are the pairs [as requested]:\n```json\n"
        + json.dumps(_pairs(3))
        + trailer
    )

    pairs, status = parse_qa_pairs(response, 3, 5)

    assert status == "ok"
    assert len(pairs) == 3


@pytest.mark.parametrize(
    ("count", "status"), [(5, "ok"), (6, "count_mismatch")], ids=["at_max", "over_max"]
)
def test_the_upper_bound_is_inclusive_and_more_than_the_maximum_is_flagged(
    count: int, status: str
) -> None:
    pairs, got = parse_qa_pairs(json.dumps(_pairs(count)), 3, 5)

    assert got == status
    assert len(pairs) == count  # the pairs are kept either way


def test_invalid_elements_are_dropped_and_a_short_count_is_flagged() -> None:
    array = [
        {"question": " Q1? ", "answers": [" A1 "]},
        {"question": "Q2?", "answers": ["A2"], "extra": "ignored"},
        "stray string",
        {"question": "Q3?"},
        {"question": "  ", "answers": ["A4"]},
    ]

    pairs, status = parse_qa_pairs(json.dumps(array), 3, 5)

    assert status == "count_mismatch"
    assert [(p.question, p.answers) for p in pairs] == [
        ("Q1?", ["A1"]),
        ("Q2?", ["A2"]),
    ]


def test_an_array_with_no_valid_pair_is_no_pairs() -> None:
    pairs, status = parse_qa_pairs('[{"question": "Q?"}, 5]', 3, 5)

    assert (pairs, status) == ([], "no_pairs")


def test_prose_and_reasoning_only_output_is_parse_failed() -> None:
    draft = '<think>draft [{"question": "d?", "answers": ["x"]}]</think>'
    response = draft + "\nI could not answer."

    assert parse_qa_pairs(response, 3, 5) == ([], "parse_failed")


@pytest.mark.parametrize("response", ["", None], ids=["empty", "none"])
def test_an_empty_response_is_parse_failed(response) -> None:
    assert parse_qa_pairs(response, 3, 5) == ([], "parse_failed")


def test_a_pair_keeps_every_answer_in_the_order_the_model_gave_them() -> None:
    array = [{"question": " Q1? ", "answers": [" second ", "first", "third"]}]

    pairs, status = parse_qa_pairs(json.dumps(array), 1, 3)

    assert status == "ok"
    # Trimmed, kept as a list, never joined, and not re-sorted.
    assert [(p.question, p.answers) for p in pairs] == [
        ("Q1?", ["second", "first", "third"])
    ]


def test_a_bare_string_answers_is_not_wrapped_into_a_list() -> None:
    array = [{"question": "Q?", "answers": "single"}]

    assert parse_qa_pairs(json.dumps(array), 1, 3) == ([], "no_pairs")


def test_one_non_string_entry_in_the_answers_list_makes_the_element_not_a_pair() -> (
    None
):
    # Not trimmed down to the good entries: the model's list is never silently changed.
    array = [{"question": "Q?", "answers": ["good", 5]}]

    assert parse_qa_pairs(json.dumps(array), 1, 3) == ([], "no_pairs")
