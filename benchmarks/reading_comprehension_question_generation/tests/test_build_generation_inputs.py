import json
from pathlib import Path
from types import ModuleType

import typer
from reading_comprehension_question_generation.prompts import prompt_for_item
from typer.testing import CliRunner


def _cli(script: ModuleType) -> typer.Typer:
    """Wrap the script's command in an app so CliRunner can invoke it."""
    app = typer.Typer()
    app.command()(script.build_generation_inputs)
    return app


def _write_items(data_root: Path, items: list[dict], language: str = "english") -> Path:
    path = data_root / language / "benchmark_items.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_builds_one_rendered_input_row_per_item_with_no_other_keys(
    tmp_path, build_inputs_script
) -> None:
    items = [
        {
            "benchmark_item_id": "A-1",
            "text_content": "First passage.",
            "language": "English",
            "grade": 1,
        },
        {
            "benchmark_item_id": "B-2",
            "text_content": "Pili aliona paka.",
            "language": "Kiswahili",
            "grade": 4,
        },
    ]
    data_root = tmp_path / "data"
    _write_items(data_root, items)

    written_path, count = build_inputs_script.build_inputs_for_language(
        "english",
        data_root,
        prompt_name=build_inputs_script.DEFAULT_PROMPT_NAME,
    )

    assert count == 2
    assert written_path == data_root / "english" / "inputs.jsonl"
    rows = _read_jsonl(written_path)
    assert [set(row) for row in rows] == [{"benchmark_item_id", "prompt"}] * 2
    for item, row in zip(items, rows, strict=True):
        assert row["benchmark_item_id"] == item["benchmark_item_id"]
        assert row["prompt"] == prompt_for_item(
            build_inputs_script.DEFAULT_PROMPT_NAME, item, item["language"]
        )
    assert "A-1" in rows[0]["prompt"] or "First passage." in rows[0]["prompt"]


def test_an_unsupported_grade_fails_naming_the_item_and_writes_nothing(
    tmp_path, build_inputs_script
) -> None:
    data_root = tmp_path / "data"
    _write_items(
        data_root,
        [
            {
                "benchmark_item_id": "X1",
                "text_content": "A passage.",
                "language": "English",
                "grade": 9,
            }
        ],
    )

    try:
        build_inputs_script.build_inputs_for_language(
            "english", data_root, prompt_name=build_inputs_script.DEFAULT_PROMPT_NAME
        )
        raised = False
    except build_inputs_script.InputsBuildError as exc:
        raised = True
        assert "X1" in str(exc)

    assert raised
    assert not (data_root / "english" / "inputs.jsonl").exists()


def test_a_missing_items_file_fails_naming_the_problem(
    tmp_path, build_inputs_script
) -> None:
    data_root = tmp_path / "data"
    (data_root / "english").mkdir(parents=True)

    try:
        build_inputs_script.build_inputs_for_language(
            "english", data_root, prompt_name=build_inputs_script.DEFAULT_PROMPT_NAME
        )
        raised = False
    except build_inputs_script.InputsBuildError as exc:
        raised = True
        assert "build_benchmark_items.py first" in str(exc)

    assert raised


def test_unsafe_language_argument_is_rejected(build_inputs_script) -> None:
    """The --language rule matches ingestion and item building: a folder name only."""
    try:
        build_inputs_script.validate_language_folder("a/b")
        raised = False
    except build_inputs_script.InputsBuildError as exc:
        raised = True
        assert "Invalid --language" in str(exc)

    assert raised


def test_cli_reports_the_written_path_and_a_readable_error(
    tmp_path, build_inputs_script
) -> None:
    runner = CliRunner()
    app = _cli(build_inputs_script)
    data_root = tmp_path / "data"
    _write_items(
        data_root,
        [
            {
                "benchmark_item_id": "A-1",
                "text_content": "First passage.",
                "language": "English",
                "grade": 1,
            }
        ],
    )

    ok = runner.invoke(app, ["--language", "english", "--data-root", str(data_root)])

    assert ok.exit_code == 0, ok.output
    assert "Built 1 input(s)" in ok.output
    assert str(data_root / "english" / "inputs.jsonl") in ok.output

    missing = runner.invoke(
        app, ["--language", "kiswahili", "--data-root", str(data_root)]
    )

    assert missing.exit_code == 1
    assert "ERROR:" in missing.output
    assert "Traceback" not in missing.output
