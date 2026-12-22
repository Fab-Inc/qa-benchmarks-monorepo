"""Opt-in smoke run with one real model. Never runs in CI.

Run with:
    RCQG_SMOKE_MODEL=<model-name> uv run pytest -m integration \
        benchmarks/reading_comprehension_question_generation/tests/test_smoke_integration.py

It needs provider credentials for the chosen model in the repo-root ``.env`` (or the
file named by ``RCQG_SMOKE_ENV_PATH``), that model registered in the repo-root
``custom_models.yaml``, and the user's local one-text workbook (the first ``.xlsx``
in ``data/english/raw/``, or the file named by ``RCQG_SMOKE_WORKBOOK``). Without
those it skips. The generation run itself goes through a real, local
``fab_benchmark_runner`` experiment (``create-experiment``/``run-experiment``, a real
subprocess, one real model call per text); it writes only into a temporary folder, so
the user's local data is untouched.
"""

import json
import os
from pathlib import Path

import pytest
from reading_comprehension_question_generation.cmd import app
from reading_comprehension_question_generation.prompts import pair_range
from typer.testing import CliRunner

PACKAGE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_DIR.parents[1]


def _local_workbook() -> Path | None:
    """The workbook to use: the env override, else the first one in data/english/raw."""
    if os.environ.get("RCQG_SMOKE_WORKBOOK"):
        return Path(os.environ["RCQG_SMOKE_WORKBOOK"])
    found = sorted((PACKAGE_DIR / "data" / "english" / "raw").glob("*.xlsx"))
    return found[0] if found else None


@pytest.mark.integration
def test_one_real_model_runs_the_documented_path_and_reports_each_count(
    tmp_path, ingest_script, build_script, build_inputs_script
) -> None:
    model = os.environ.get("RCQG_SMOKE_MODEL")
    workbook = _local_workbook()
    if not model:
        pytest.skip("RCQG_SMOKE_MODEL not set (the model to call, chosen at run time)")
    if workbook is None or not workbook.is_file():
        pytest.skip("no local workbook in data/english/raw/ (or RCQG_SMOKE_WORKBOOK)")

    data_root = tmp_path / "data"
    ingest_script.ingest_workbook(workbook, "english", data_root)
    items_path, item_count = build_script.build_items_for_language("english", data_root)
    assert item_count >= 1
    inputs_path, input_count = build_inputs_script.build_inputs_for_language(
        "english", data_root, prompt_name=build_inputs_script.DEFAULT_PROMPT_NAME
    )
    assert input_count == item_count

    runner = CliRunner()
    experiment_dir = tmp_path / "out" / "smoke-it"
    env_path = os.environ.get("RCQG_SMOKE_ENV_PATH", str(REPO_ROOT / ".env"))

    created = runner.invoke(
        app,
        [
            "create-experiment",
            "--inputs",
            str(inputs_path),
            "--dest",
            str(experiment_dir),
            "--max-tokens",
            "none",
        ],
    )
    assert created.exit_code == 0, created.output

    config_path = tmp_path / "run.json"
    config_path.write_text(
        json.dumps(
            {
                "experiment": str(experiment_dir),
                "models": [model],
                "custom_models_path": str(REPO_ROOT / "custom_models.yaml"),
                "env_path": env_path,
                "model_workers": 1,
            }
        ),
        encoding="utf-8",
    )
    run = runner.invoke(app, ["run-experiment", "--config", str(config_path)])
    assert run.exit_code == 0, run.output

    extract = runner.invoke(
        app,
        [
            "extract-pairs",
            "--experiment-dir",
            str(experiment_dir),
            "--items-path",
            str(items_path),
        ],
    )
    assert extract.exit_code == 0, (
        extract.output
    )  # a parse problem is reported, not raised

    grades = {
        json.loads(line)["benchmark_item_id"]: json.loads(line)["grade"]
        for line in items_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    statuses = [
        json.loads(line)
        for line in (experiment_dir / "response_status.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(statuses) == item_count
    for row in statuses:
        low, high = pair_range(grades[row["benchmark_item_id"]])
        assert (row["min_pairs"], row["max_pairs"]) == (low, high)
        if row["parse_status"] == "ok":
            assert low <= row["extracted_pairs"] <= high
        else:  # a failure is reported explicitly, never silently dropped
            assert row["parse_status"] in {
                "count_mismatch",
                "parse_failed",
                "no_pairs",
                "call_error",
            }
