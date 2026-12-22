"""End-to-end test of the documented path through a real local fab-bench experiment.

A one-text workbook is generated in ``tmp_path``; ingestion, item building and inputs
building run through the same functions the scripts call. The generation run itself
goes through a real, local ``fab_benchmark_runner`` experiment, created and run by
``tests/fixtures/fake_fab_bench_run.py`` -- a subprocess in that package's own
environment, the same way ``fab_bench_subprocess.run_fab_bench`` shells out to the
real ``fab-bench`` CLI -- with a canned model call in place of any provider or
network call. Extraction then runs on the real experiment folder it wrote.
"""

import json
import subprocess
from pathlib import Path

from reading_comprehension_question_generation.pairs import extract_run

FIXTURES_DIR = Path(__file__).parent / "fixtures"
FAB_BENCHMARK_RUNNER_DIR = (
    Path(__file__).resolve().parents[3] / "packages" / "fab_benchmark_runner"
)


def _run_fake_fab_bench(
    inputs_path: Path, dest: Path, registry_path: Path, model: str
) -> None:
    result = subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(FAB_BENCHMARK_RUNNER_DIR),
            "python",
            str(FIXTURES_DIR / "fake_fab_bench_run.py"),
            str(inputs_path),
            str(dest),
            str(registry_path),
            model,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_one_text_one_model_goes_from_workbook_to_three_pairs(
    tmp_path,
    ingest_script,
    build_script,
    build_inputs_script,
    text_row,
    write_workbook,
) -> None:
    workbook = write_workbook(
        tmp_path / "one_text.xlsx",
        [
            text_row(
                text_id="ENG-E2E-001", text_content="A hen sat on a mat.", grade="2"
            )
        ],
    )
    data_root = tmp_path / "data"
    ingest_script.ingest_workbook(workbook, "english", data_root)
    items_path, item_count = build_script.build_items_for_language("english", data_root)
    assert item_count == 1
    inputs_path, input_count = build_inputs_script.build_inputs_for_language(
        "english", data_root, prompt_name=build_inputs_script.DEFAULT_PROMPT_NAME
    )
    assert input_count == 1

    registry_path = tmp_path / "custom_models.yaml"
    registry_path.write_text(
        json.dumps({"provider-a": {"models": {"model-a": {}}}}), encoding="utf-8"
    )
    experiment_dir = tmp_path / "experiment"
    _run_fake_fab_bench(inputs_path, experiment_dir, registry_path, "model-a")

    summary = extract_run(experiment_dir, items_path)

    assert summary["models"]["model-a"] == {
        "responses": 1,
        "total_pairs": 3,
        "status_counts": {"ok": 1},
    }
    assert summary["items_file"]["match"] is True
    pairs = [
        json.loads(line)
        for line in (experiment_dir / "pairs.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(pairs) == 3
    assert {(p["text_id"], p["benchmark_item_id"], p["model"]) for p in pairs} == {
        ("ENG-E2E-001", "ENG-E2E-001", "model-a")
    }
