import json
from pathlib import Path

import pytest
from reading_comprehension_question_generation.items import load_items
from reading_comprehension_question_generation.pairs import (
    ExtractionError,
    _rendered_inputs_sha256,
    extract_run,
)
from reading_comprehension_question_generation.prompts import DEFAULT_PROMPT_NAME

THREE = json.dumps([{"question": f"Q{i}?", "answers": [f"A{i}"]} for i in (1, 2, 3)])


def _write_items(path: Path, grades: dict[str, int]) -> Path:
    """Write an items file; extraction reads each item's grade from it."""
    path.write_text(
        "".join(
            json.dumps(
                {
                    "benchmark_item_id": item_id,
                    "text_content": "A passage.",
                    "language": "English",
                    "grade": grade,
                }
            )
            + "\n"
            for item_id, grade in grades.items()
        ),
        encoding="utf-8",
    )
    return path


def _inputs_sha256(items_path: Path) -> str:
    """The inputs hash ``fab-bench`` would record for this items file's prompts."""
    items, _ = load_items(items_path)
    return _rendered_inputs_sha256(items, DEFAULT_PROMPT_NAME)


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_ok_responses_become_linked_pairs_and_a_per_model_summary(
    tmp_path, write_run_dir
) -> None:
    items = _write_items(tmp_path / "items.jsonl", {"i-1": 2, "i-2": 3})
    run_dir = write_run_dir(
        tmp_path,
        {
            "m-a": [
                {"benchmark_item_id": "i-1", "output": THREE},
                {"benchmark_item_id": "i-2", "output": THREE},
            ],
            "m-b": [{"benchmark_item_id": "i-1", "output": THREE}],
        },
        items_path=items,
        inputs_sha256=_inputs_sha256(items),
    )

    summary = extract_run(run_dir, items)

    pairs = _read_jsonl(run_dir / "pairs.jsonl")
    assert len(pairs) == 9
    for pair in pairs:
        assert set(pair) == {
            "experiment_id",
            "model",
            "benchmark_item_id",
            "text_id",
            "pair_index",
            "question",
            "answers",
            "parse_status",
            "min_pairs",
            "max_pairs",
            "extracted_pairs",
        }
        assert pair["text_id"] == pair["benchmark_item_id"]
        assert pair["parse_status"] == "ok"
        assert pair["extracted_pairs"] == 3
    first = [p for p in pairs if (p["model"], p["benchmark_item_id"]) == ("m-a", "i-1")]
    assert [p["pair_index"] for p in first] == [1, 2, 3]
    assert [p["question"] for p in first] == ["Q1?", "Q2?", "Q3?"]
    # The output keeps the answers as a list (never a joined string); no `answer` key.
    assert [p["answers"] for p in first] == [["A1"], ["A2"], ["A3"]]
    assert summary["models"]["m-a"] == {
        "responses": 2,
        "total_pairs": 6,
        "status_counts": {"ok": 2},
    }
    assert summary["models"]["m-b"]["total_pairs"] == 3
    # Each response is checked against the range for its own item's grade.
    ranges = {(p["benchmark_item_id"], p["min_pairs"], p["max_pairs"]) for p in pairs}
    assert ranges == {("i-1", 3, 4), ("i-2", 3, 5)}  # grade 2 and grade 3
    assert summary["pair_ranges"]["4"] == {"min_pairs": 4, "max_pairs": 6}
    assert summary["items_file"]["match"] is True
    assert json.loads((run_dir / "extraction_summary.json").read_text()) == summary


def test_unparseable_response_is_reported_and_counted_per_model(
    tmp_path, write_run_dir
) -> None:
    run_dir = write_run_dir(
        tmp_path,
        {
            "good": [{"benchmark_item_id": "i-1", "output": THREE}],
            "bad": [{"benchmark_item_id": "i-1", "output": "Sorry, no JSON here."}],
        },
    )

    summary = extract_run(run_dir, run_dir / "items.jsonl")

    statuses = {r["model"]: r for r in _read_jsonl(run_dir / "response_status.jsonl")}
    assert statuses["bad"]["parse_status"] == "parse_failed"
    assert statuses["bad"]["extracted_pairs"] == 0
    assert summary["models"]["bad"]["status_counts"] == {"parse_failed": 1}
    assert summary["models"]["good"]["status_counts"] == {"ok": 1}
    assert not [p for p in _read_jsonl(run_dir / "pairs.jsonl") if p["model"] == "bad"]


def test_array_without_a_valid_pair_is_reported_as_no_pairs(
    tmp_path, write_run_dir
) -> None:
    run_dir = write_run_dir(
        tmp_path,
        {"bad": [{"benchmark_item_id": "i-1", "output": '[{"question": "Q?"}]'}]},
    )

    summary = extract_run(run_dir, run_dir / "items.jsonl")

    assert summary["models"]["bad"]["status_counts"] == {"no_pairs": 1}
    assert summary["models"]["bad"]["total_pairs"] == 0
    assert _read_jsonl(run_dir / "pairs.jsonl") == []


def test_count_mismatch_keeps_the_extracted_pairs_and_flags_each(
    tmp_path, write_run_dir
) -> None:
    # Grade 4 asks for 4 to 6 pairs, so 3 is short.
    run_dir = write_run_dir(
        tmp_path,
        {"short": [{"benchmark_item_id": "i-1", "output": THREE}]},
        grades={"i-1": 4},
    )

    summary = extract_run(run_dir, run_dir / "items.jsonl")

    pairs = _read_jsonl(run_dir / "pairs.jsonl")
    assert [p["parse_status"] for p in pairs] == ["count_mismatch"] * 3
    assert {(p["min_pairs"], p["max_pairs"], p["extracted_pairs"]) for p in pairs} == {
        (4, 6, 3)
    }
    assert summary["models"]["short"]["status_counts"] == {"count_mismatch": 1}
    assert summary["models"]["short"]["total_pairs"] == 3


def test_a_failed_call_is_reported_as_call_error_and_not_parsed(
    tmp_path, write_run_dir
) -> None:
    run_dir = write_run_dir(
        tmp_path,
        {
            "down": [
                {"benchmark_item_id": "i-1", "call_status": "error", "output": THREE}
            ]
        },
    )

    summary = extract_run(run_dir, run_dir / "items.jsonl")

    (status,) = _read_jsonl(run_dir / "response_status.jsonl")
    assert (status["call_status"], status["parse_status"]) == ("error", "call_error")
    assert summary["models"]["down"]["status_counts"] == {"call_error": 1}
    assert _read_jsonl(run_dir / "pairs.jsonl") == []


def test_a_changed_items_file_is_flagged_in_the_summary(
    tmp_path, write_run_dir
) -> None:
    """The recorded inputs hash no longer matches after the items file changes."""
    items = _write_items(tmp_path / "items.jsonl", {"i-1": 3})
    sha = _inputs_sha256(items)
    run_dir = write_run_dir(
        tmp_path,
        {"m": [{"benchmark_item_id": "i-1", "output": THREE}]},
        items_path=items,
        inputs_sha256=sha,
    )
    # Still a valid item (same grade), but a different set of items than recorded.
    _write_items(items, {"i-1": 3, "i-2": 3})

    summary = extract_run(run_dir, items)

    assert summary["items_file"]["match"] is False
    assert summary["items_file"]["recorded_inputs_sha256"] == sha


def test_a_run_without_response_files_is_an_error(tmp_path) -> None:
    (tmp_path / "empty-run" / "responses").mkdir(parents=True)

    with pytest.raises(ExtractionError, match="No response files found"):
        extract_run(tmp_path / "empty-run")


def test_extract_run_without_an_items_path_is_a_readable_error(
    tmp_path, write_run_dir
) -> None:
    """``fab-bench`` records no items path of its own, so one is always required."""
    run_dir = write_run_dir(
        tmp_path, {"m": [{"benchmark_item_id": "i-1", "output": THREE}]}
    )

    with pytest.raises(ExtractionError, match="Cannot find the items file"):
        extract_run(run_dir)


def test_a_malformed_response_line_names_the_file_and_line(
    tmp_path, write_run_dir
) -> None:
    run_dir = write_run_dir(
        tmp_path, {"m": [{"benchmark_item_id": "i-1", "output": THREE}]}
    )
    response_file = run_dir / "responses" / "responses_m.jsonl"
    # A blank line in between is skipped, not counted as a malformed row.
    response_file.write_text(
        response_file.read_text(encoding="utf-8") + "\n{broken\n", encoding="utf-8"
    )

    with pytest.raises(ExtractionError, match=r"responses_m\.jsonl:3: invalid JSON"):
        extract_run(run_dir, run_dir / "items.jsonl")


def test_a_missing_experiment_record_is_an_error(tmp_path, write_run_dir) -> None:
    run_dir = write_run_dir(
        tmp_path, {"m": [{"benchmark_item_id": "i-1", "output": THREE}]}
    )
    (run_dir / "experiment.json").unlink()

    with pytest.raises(ExtractionError, match="No experiment.json found"):
        extract_run(run_dir, run_dir / "items.jsonl")


def test_an_invalid_experiment_record_is_an_error(tmp_path, write_run_dir) -> None:
    run_dir = write_run_dir(
        tmp_path, {"m": [{"benchmark_item_id": "i-1", "output": THREE}]}
    )
    (run_dir / "experiment.json").write_text("not json", encoding="utf-8")

    with pytest.raises(ExtractionError, match="Invalid JSON in"):
        extract_run(run_dir, run_dir / "items.jsonl")


def test_an_unreadable_items_file_is_an_error(tmp_path, write_run_dir) -> None:
    items = tmp_path / "items.jsonl"
    items.write_text("not json\n", encoding="utf-8")
    run_dir = write_run_dir(
        tmp_path,
        {"m": [{"benchmark_item_id": "i-1", "output": THREE}]},
        items_path=items,
    )

    with pytest.raises(ExtractionError, match="Could not read items file"):
        extract_run(run_dir, items)


def test_a_response_whose_item_has_an_unsupported_grade_is_reported_not_fatal(
    tmp_path, write_run_dir
) -> None:
    run_dir = write_run_dir(
        tmp_path,
        {"m": [{"benchmark_item_id": "i-1", "output": THREE}]},
        grades={"i-1": 9},
    )

    summary = extract_run(run_dir, run_dir / "items.jsonl")

    (status,) = _read_jsonl(run_dir / "response_status.jsonl")
    assert status["parse_status"] == "no_pair_range"
    assert "item 'i-1' has grade 9 with no pair range" in status["status_detail"]
    assert summary["models"]["m"]["status_counts"] == {"no_pair_range": 1}


def test_an_items_file_with_an_unsupported_grade_cannot_be_hash_checked(
    tmp_path, write_run_dir
) -> None:
    """An item whose grade can no longer be rendered means no current hash, not an
    error: the mismatch is reported (``match`` stays ``None``), extraction still
    runs."""
    items = _write_items(tmp_path / "items.jsonl", {"i-1": 9})
    run_dir = write_run_dir(
        tmp_path,
        {"m": [{"benchmark_item_id": "i-1", "output": THREE}]},
        items_path=items,
        inputs_sha256="some-recorded-hash",
    )

    summary = extract_run(run_dir, items)

    assert summary["items_file"]["current_inputs_sha256"] is None
    assert summary["items_file"]["match"] is None


def test_a_response_whose_item_is_not_in_the_items_file_is_reported_not_fatal(
    tmp_path, write_run_dir
) -> None:
    # The range comes from the item's grade, so there is no honest range for "zz": that
    # response is reported as no_pair_range and the others in the run are extracted.
    items = _write_items(tmp_path / "items.jsonl", {"i-1": 2})
    run_dir = write_run_dir(
        tmp_path,
        {
            "m": [{"benchmark_item_id": "i-1", "output": THREE}],
            "n": [{"benchmark_item_id": "zz", "output": THREE}],
        },
        items_path=items,
    )

    summary = extract_run(run_dir, items)

    statuses = {r["model"]: r for r in _read_jsonl(run_dir / "response_status.jsonl")}
    assert statuses["m"]["parse_status"] == "ok"
    lost = statuses["n"]
    assert lost["parse_status"] == "no_pair_range"
    assert (lost["min_pairs"], lost["max_pairs"], lost["extracted_pairs"]) == (
        None,
        None,
        0,
    )
    assert "item 'zz' is not in the items file" in lost["status_detail"]
    # Not parsed, so it has no pair lines, like a failed call.
    assert {p["model"] for p in _read_jsonl(run_dir / "pairs.jsonl")} == {"m"}
    assert summary["models"]["n"]["status_counts"] == {"no_pair_range": 1}
