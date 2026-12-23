"""
Runs go through the real shared harness with an injected fake evaluator and a temporary
fake ``custom_models.yaml``. No provider, network, or GCS call is made.
"""

import json
import sys
from importlib.metadata import entry_points
from pathlib import Path

import phonics_benchmark.cmd as phonics_cmd
import pytest
import typer
from reading_comprehension_question_generation import cmd
from reading_comprehension_question_generation.cmd import app
from reading_comprehension_question_generation.prompts import (
    DEFAULT_PROMPT_NAME,
    build_generation_prompt,
)
from typer.testing import CliRunner

THREE = json.dumps([{"question": f"Q{i}?", "answers": [f"A{i}"]} for i in (1, 2, 3)])
ITEMS = [
    {
        "benchmark_item_id": "en-1",
        "text_content": "A hen sat.",
        "language": "English",
        "grade": 2,
    },
    {
        "benchmark_item_id": "sw-1",
        "text_content": "Pili aliona paka.",
        "language": "Kiswahili",
        "grade": 4,
    },
]


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture()
def items_file(tmp_path: Path) -> Path:
    path = tmp_path / "items.jsonl"
    path.write_text("".join(json.dumps(i) + "\n" for i in ITEMS), encoding="utf-8")
    return path


@pytest.fixture()
def models_file(tmp_path: Path) -> Path:
    path = tmp_path / "custom_models.yaml"
    path.write_text(
        json.dumps({"provider-a": {"models": {"model-a": {}}}}), encoding="utf-8"
    )
    return path


@pytest.fixture()
def evaluator(monkeypatch):
    """Route the command's harness call through a controllable fake evaluator.

    ``state["output"]`` is what the fake model returns; ``state["prompts"]`` records
    every prompt it was called with.
    """
    state = {"output": THREE, "prompts": []}

    def fake(_config, _model, _item, prompt):
        state["prompts"].append(prompt)
        return {"output": state["output"]}

    real_execute_run = phonics_cmd.execute_run
    monkeypatch.setattr(
        phonics_cmd,
        "execute_run",
        lambda config, **kwargs: real_execute_run(config, evaluator=fake, **kwargs),
    )
    return state


def _options_args(
    tmp_path: Path,
    items_file: Path,
    models_file: Path,
    *extra: str,
    with_items_path: bool = True,
):
    args = [
        "run-generation",
        "--language",
        "english",
        "--models",
        "model-a",
        "--run-id",
        "opt-run",
        "--output-dir",
        str(tmp_path / "out"),
        "--custom-models-path",
        str(models_file),
        "--skip-models-download",
        "--model-workers",
        "1",
        *extra,
    ]
    if with_items_path:
        args += ["--items-path", str(items_file)]
    return args


def _write_config(tmp_path, models_file, **overrides) -> Path:
    config = {
        "run_id": "cfg-run",
        "language": "english",
        "items_path": "items.jsonl",
        "output_dir": "out",
        "models": ["model-a"],
        "custom_models_path": str(models_file),
        "model_workers": 1,
        **overrides,
    }
    path = tmp_path / "run.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _rows(run_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for path in sorted((run_dir / "responses").glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_both_console_scripts_resolve_to_main_and_help_lists_the_commands(
    runner, monkeypatch, capsys
) -> None:
    scripts = {
        ep.name: ep.value
        for ep in entry_points(group="console_scripts")
        if ep.name in {"reading-comprehension-question-generation", "rcqg"}
    }
    target = "reading_comprehension_question_generation.cmd:main"
    assert scripts == {
        "reading-comprehension-question-generation": target,
        "rcqg": target,
    }

    assert "Usage:" in runner.invoke(app).output
    monkeypatch.setattr(sys, "argv", ["rcqg", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        cmd.main()
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    for command in (
        "run-generation",
        "extract-pairs",
        "upload-results",
        "fetch-results",
    ):
        assert command in help_text


def test_run_from_options_writes_the_standard_layout_with_run_time_prompts(
    runner, tmp_path, monkeypatch, evaluator, models_file, items_file
) -> None:
    # The default items path is data/<language>/benchmark_items.jsonl, so point the
    # data root at tmp_path and omit --items-path.
    monkeypatch.setattr(cmd, "DEFAULT_DATA_ROOT", tmp_path / "data")
    (tmp_path / "data" / "english").mkdir(parents=True)
    (tmp_path / "data" / "english" / "benchmark_items.jsonl").write_bytes(
        items_file.read_bytes()
    )
    args = _options_args(tmp_path, items_file, models_file, with_items_path=False)

    result = runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    run_dir = tmp_path / "out" / "opt-run"
    for name in ("config.json", "log.json", "responses/responses_model-a.jsonl"):
        assert (run_dir / name).is_file(), name
    rows = {r["benchmark_item_id"]: r for r in _rows(run_dir)}
    assert set(rows) == {"en-1", "sw-1"}
    for item in ITEMS:
        row = rows[item["benchmark_item_id"]]
        assert row["task"] == "question-generation"
        assert row["language"] == "english"  # the run's data folder, not the item's
        assert row["prompt"] == build_generation_prompt(
            DEFAULT_PROMPT_NAME, item["text_content"], item["language"], item["grade"]
        )
    assert "Kiswahili" in rows["sw-1"]["prompt"]
    assert "grade 4 learners" in rows["sw-1"]["prompt"]
    assert "prompt" not in items_file.read_text(encoding="utf-8")


def test_run_from_a_config_file_uses_the_default_prompt_name(
    runner, tmp_path, evaluator, models_file, items_file
) -> None:
    config_path = _write_config(tmp_path, models_file)

    result = runner.invoke(
        app, ["run-generation", "--config", str(config_path), "--skip-models-download"]
    )

    assert result.exit_code == 0, result.output
    rows = _rows(tmp_path / "out" / "cfg-run")
    assert len(rows) == 2
    assert {r["prompt_name"] for r in rows} == {"question_generation"}
    assert {r["task"] for r in rows} == {"question-generation"}


def test_an_identical_rerun_uses_the_cache(
    runner, tmp_path, evaluator, models_file, items_file
) -> None:
    args = _options_args(tmp_path, items_file, models_file)
    assert runner.invoke(app, args).exit_code == 0
    assert len(evaluator["prompts"]) == 2

    second = runner.invoke(app, args)

    assert second.exit_code == 0, second.output
    assert len(evaluator["prompts"]) == 2


def test_force_reruns_every_pair(
    runner, tmp_path, evaluator, models_file, items_file
) -> None:
    assert (
        runner.invoke(app, _options_args(tmp_path, items_file, models_file)).exit_code
        == 0
    )

    forced = runner.invoke(
        app, _options_args(tmp_path, items_file, models_file, "--force")
    )

    assert forced.exit_code == 0, forced.output
    assert len(evaluator["prompts"]) == 4


def test_retry_errors_reruns_only_the_failed_rows(
    runner, tmp_path, evaluator, models_file, items_file
) -> None:
    evaluator["output"] = ""
    failed = runner.invoke(app, _options_args(tmp_path, items_file, models_file))
    assert failed.exit_code == 1
    assert {r["call_status"] for r in _rows(tmp_path / "out" / "opt-run")} == {"error"}

    evaluator["output"] = THREE
    retried = runner.invoke(
        app, _options_args(tmp_path, items_file, models_file, "--retry-errors")
    )

    assert retried.exit_code == 0, retried.output
    assert len(evaluator["prompts"]) == 4  # 2 failed calls, then 2 retried calls
    assert {r["call_status"] for r in _rows(tmp_path / "out" / "opt-run")} == {
        "success"
    }


def test_a_task_key_in_the_config_is_rejected(
    runner, tmp_path, evaluator, models_file, items_file
) -> None:
    config_path = _write_config(tmp_path, models_file, task="something-else")

    result = runner.invoke(
        app, ["run-generation", "--config", str(config_path), "--skip-models-download"]
    )

    assert result.exit_code == 1
    assert "'task' is selected by the CLI command" in result.output


def test_a_run_without_models_is_a_readable_error(
    runner, tmp_path, evaluator, items_file
) -> None:
    result = runner.invoke(
        app,
        [
            "run-generation",
            "--language",
            "english",
            "--items-path",
            str(items_file),
            "--skip-models-download",
        ],
    )

    assert result.exit_code == 1
    assert "ERROR:" in result.output
    assert "Traceback" not in result.output


def test_no_option_or_config_key_changes_the_pair_count(
    runner, tmp_path, evaluator, models_file, items_file
) -> None:
    command = typer.main.get_group(app).commands["run-generation"]
    option_names = {name for p in command.params for name in p.opts}
    assert not [n for n in option_names if "pair" in n or "num" in n or "count" in n]

    config_path = _write_config(tmp_path, models_file, num_pairs=7, pair_count=7)
    result = runner.invoke(
        app, ["run-generation", "--config", str(config_path), "--skip-models-download"]
    )

    assert result.exit_code == 0, result.output
    assert len(evaluator["prompts"]) == 2
    # The two items are grade 2 and grade 4, so the ranges come from the grades only.
    grade_2, grade_4 = evaluator["prompts"]  # item order: en-1 (2), sw-1 (4)
    assert "between 3 and 4 question and answer pairs" in grade_2
    assert "between 4 and 6 question and answer pairs" in grade_4


def test_extract_pairs_reports_parse_problems_and_still_exits_zero(
    runner, tmp_path, write_run_dir
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    write_run_dir(
        out,
        {
            "good": [{"benchmark_item_id": "i-1", "output": THREE}],
            "bad": [{"benchmark_item_id": "i-1", "output": "no json"}],
        },
        run_id="r1",
    )

    result = runner.invoke(
        app, ["extract-pairs", "--run-id", "r1", "--output-dir", str(out)]
    )

    assert result.exit_code == 0, result.output
    assert "good: 1 response(s), 3 pair(s); ok=1" in result.output
    assert "bad: 1 response(s), 0 pair(s); parse_failed=1" in result.output
    for name in ("pairs.jsonl", "response_status.jsonl", "extraction_summary.json"):
        assert (out / "r1" / name).is_file()


def test_extract_pairs_needs_a_run_to_read(runner) -> None:
    result = runner.invoke(app, ["extract-pairs"])

    assert result.exit_code == 1
    assert "give --run-dir, or --run-id with --output-dir" in result.output


def test_extract_pairs_for_a_missing_run_is_a_readable_error(runner, tmp_path) -> None:
    result = runner.invoke(
        app, ["extract-pairs", "--run-id", "nope", "--output-dir", str(tmp_path)]
    )

    assert result.exit_code == 1
    assert "No response files found" in result.output
    assert "Traceback" not in result.output


def test_results_dest_is_forwarded_to_the_run_config(
    runner, tmp_path, monkeypatch, models_file, items_file
) -> None:
    seen = {}

    def fake_sync(run_config, **kwargs):
        seen["config"] = run_config
        return {"error_count": 0}

    monkeypatch.setattr(cmd, "_execute_with_optional_sync", fake_sync)
    monkeypatch.setattr(cmd, "_echo_run_output", lambda output: None)
    dest = "gs://example-bucket/rcqg/runs/opt-run/"

    result = runner.invoke(
        app, _options_args(tmp_path, items_file, models_file, "--results-dest", dest)
    )

    assert result.exit_code == 0, result.output
    assert seen["config"].results_dest == dest


# --- judge-pairs ------------------------------------------------------------------
#
# ``build_judge_llm`` is the command's one fdllm function; these tests replace it
# with the ``FakeJudge`` stand-in, so no model setup, provider or network is used.

JUDGE = "judge-x"


@pytest.fixture()
def judge_llm(monkeypatch, fake_judge):
    """Replace the command's fdllm setup with a stand-in judge.

    Returns a dict: ``judge`` is the stand-in to configure; ``setups`` records the
    ``(judge_model, kwargs)`` of each setup call.
    """
    state = {"judge": fake_judge(), "setups": []}

    def build(judge_model, **kwargs):
        state["setups"].append((judge_model, kwargs))
        return state["judge"]

    monkeypatch.setattr(cmd, "build_judge_llm", build)
    return state


def _judge_args(run_dir: Path, *extra: str) -> list[str]:
    return ["judge-pairs", "--run-dir", str(run_dir), "--judge-model", JUDGE, *extra]


def _tree_bytes(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_judge_pairs_writes_a_per_model_summary_and_prints_it(
    runner, judging_run, judge_llm
) -> None:
    run_dir = judging_run()

    result = runner.invoke(app, _judge_args(run_dir, "--workers", "2"))

    assert result.exit_code == 0, result.output
    out = run_dir / "judgments" / JUDGE
    summary = json.loads((out / "judge_summary.json").read_text(encoding="utf-8"))
    pair_rows = [
        json.loads(line)
        for line in (out / "pair_judgments.jsonl").open(encoding="utf-8")
    ]
    set_rows = [
        json.loads(line)
        for line in (out / "set_judgments.jsonl").open(encoding="utf-8")
    ]
    # AC-007: the one judge model named on the command line, everywhere.
    assert judge_llm["setups"][0][0] == JUDGE
    assert {row["judge_model"] for row in pair_rows + set_rows} == {JUDGE}
    assert summary["judge_model"] == JUDGE
    # AC-028: counts and means per generation model, keyed by name, no ranking.
    # The exact dicts below also prove benchmark_score is the only aggregate of
    # a model's benchmark item scores.
    assert list(summary) == [
        "run_id", "judge_model", "view_config", "rubrics", "items_file",
        "passage_missing", "models",
    ]  # fmt: skip
    assert summary["run_id"] == "jrun"
    # gone-1 is not in the items file, so it was never parsed (no_pair_range),
    # not a passage curated away after extraction; passage_missing stays empty.
    assert summary["passage_missing"] == []
    assert list(summary["models"]) == ["m-a", "m-b"]
    pair_scores = [row["final_score"] for row in pair_rows]
    set_scores = [row["final_score"] for row in set_rows]
    status = {
        row["benchmark_item_id"]: row
        for row in map(
            json.loads, (run_dir / "response_status.jsonl").open(encoding="utf-8")
        )
        if row["model"] == "m-a"
    }

    def item_score(item_id: str) -> float:
        # AC-029: 0.5 x (sum of pair scores / larger of min_pairs and extracted)
        # + 0.5 x set score. sw-1 (grade 4) needs at least 4 pairs but extracted
        # only 2, so its missing pairs count as 0 (divisor 4, not 2).
        def scores(rows: list[dict]) -> list[float]:
            return [r["final_score"] for r in rows if r["benchmark_item_id"] == item_id]

        pairs = scores(pair_rows)
        (set_score,) = scores(set_rows)
        row = status[item_id]
        divisor = max(row["min_pairs"], row["extracted_pairs"])
        return 0.5 * sum(pairs) / divisor + 0.5 * set_score

    assert (status["sw-1"]["min_pairs"], status["sw-1"]["extracted_pairs"]) == (
        4,
        2,
    )
    m_a_items = {"en-1": item_score("en-1"), "sw-1": item_score("sw-1")}
    assert summary["models"]["m-a"] == {
        "pairs_judged": 5,
        "sets_judged": 2,
        "pair_judgments_with_failed_sections": 0,
        "set_judgments_with_failed_sections": 0,
        "not_judged_by_status": {},
        "passage_missing": {"pairs": 0, "responses": 0},
        "mean_pair_score": sum(pair_scores) / 5,
        "pairs_scored": 5,
        "mean_set_score": sum(set_scores) / 2,
        "sets_scored": 2,
        "benchmark_item_scores": m_a_items,
        # AC-030: the mean of the scored items, in benchmark_item_id order.
        "benchmark_score": (m_a_items["en-1"] + m_a_items["sw-1"]) / 2,
        "benchmark_items_scored": 2,
        "benchmark_items_unscored_by_reason": {},
    }
    # The benchmark keys close each model's summary, in the spec's order.
    for counts in summary["models"].values():
        assert list(counts)[-4:] == [
            "benchmark_item_scores", "benchmark_score",
            "benchmark_items_scored", "benchmark_items_unscored_by_reason",
        ]  # fmt: skip
    # AC-009: zero-pair responses are counted by status, never judged.
    # AC-029: parse_failed en-1 is the model's loss and scores 0.0; call_error
    # sw-1 and no_pair_range gone-1 (not in the items file, so there's no honest
    # range to judge it against) are each unscored under their own reason.
    # AC-030: the 0.0 item counts in the mean, so m-b scores 0.0, not null.
    assert summary["models"]["m-b"] == {
        "pairs_judged": 0,
        "sets_judged": 0,
        "pair_judgments_with_failed_sections": 0,
        "set_judgments_with_failed_sections": 0,
        "not_judged_by_status": {
            "call_error": 1,
            "no_pair_range": 1,
            "parse_failed": 1,
        },
        "passage_missing": {"pairs": 0, "responses": 0},
        "mean_pair_score": None,
        "pairs_scored": 0,
        "mean_set_score": None,
        "sets_scored": 0,
        "benchmark_item_scores": {"en-1": 0.0, "gone-1": None, "sw-1": None},
        "benchmark_score": 0.0,
        "benchmark_items_scored": 1,
        "benchmark_items_unscored_by_reason": {"call_error": 1, "no_pair_range": 1},
    }
    # AC-030: scored plus unscored covers every status row of each model.
    statuses = list(
        map(json.loads, (run_dir / "response_status.jsonl").open(encoding="utf-8"))
    )
    for model, counts in summary["models"].items():
        assert counts["benchmark_items_scored"] + sum(
            counts["benchmark_items_unscored_by_reason"].values()
        ) == sum(1 for row in statuses if row["model"] == model)
    assert not [row for row in pair_rows + set_rows if row["model"] == "m-b"]
    assert "Run: jrun, judge model: judge-x" in result.output
    assert "0 reused" in result.output and "0 failed" in result.output
    assert "  m-a: 5 pair(s) judged (0 with failed sections)" in result.output
    assert "m-b: 0 pair(s) judged" in result.output
    assert "not judged: call_error=1, no_pair_range=1, parse_failed=1" in result.output
    # AC-028/AC-030: each model's line gives its benchmark score and the items
    # it covers and leaves out, models in name order.
    lines = result.output.splitlines()
    m_a_line = next(line for line in lines if "m-a:" in line)
    m_b_line = next(line for line in lines if "m-b:" in line)
    assert lines.index(m_a_line) < lines.index(m_b_line)
    m_a_score = summary["models"]["m-a"]["benchmark_score"]
    assert m_a_line.endswith(
        f"; benchmark score {m_a_score:.1f} over 2 benchmark item(s) scored, 0 unscored"
    )
    assert m_b_line.endswith(
        "; benchmark score 0.0 over 1 benchmark item(s) scored, "
        "2 unscored (call_error=1, no_pair_range=1); "
        "not judged: call_error=1, no_pair_range=1, parse_failed=1"
    )
    assert "WARNING: passages not verified" not in result.output


def test_judge_pairs_writes_only_under_judgments_and_keeps_the_run_files(
    runner, judging_run, judge_llm
) -> None:
    run_dir = judging_run()
    before = _tree_bytes(run_dir)

    result = runner.invoke(app, _judge_args(run_dir))

    assert result.exit_code == 0, result.output
    after = _tree_bytes(run_dir)
    # AC-012: responses/, pairs.jsonl, response_status.jsonl,
    # extraction_summary.json, config.json and log.json are byte-identical.
    assert {k: v for k, v in after.items() if not k.startswith("judgments")} == before
    assert sorted(k for k in after if k.startswith("judgments")) == [
        str(Path("judgments", JUDGE, name))
        for name in (
            "judge_calls.jsonl",
            "judge_summary.json",
            "pair_judgments.jsonl",
            "set_judgments.jsonl",
        )
    ]


def test_judge_pairs_exits_zero_and_counts_judge_calls_that_failed(
    runner, judging_run, judge_llm, no_retry_sleep
) -> None:
    run_dir = judging_run()
    judge_llm["judge"].fail = {"S5_coverage"}

    result = runner.invoke(app, _judge_args(run_dir))

    # AC-010: failed judge calls do not stop the run or fail the command.
    assert result.exit_code == 0, result.output
    assert "2 failed" in result.output
    assert "2 set(s) judged (2 with failed sections), mean set score n/a" in (
        result.output
    )


def test_judge_pairs_on_a_run_without_pairs_jsonl_is_a_readable_error(
    runner, judging_run, judge_llm
) -> None:
    run_dir = judging_run()
    (run_dir / "pairs.jsonl").unlink()

    result = runner.invoke(app, _judge_args(run_dir))

    # AC-011: names the file and problem, non-zero exit, no traceback.
    assert result.exit_code == 1
    assert "ERROR: Cannot read" in result.output
    assert str(run_dir / "pairs.jsonl") in result.output
    assert "Traceback" not in result.output
    assert judge_llm["setups"] == []


def test_judge_pairs_stops_before_any_judge_call_when_the_items_file_changed(
    runner, judging_run, judge_llm
) -> None:
    run_dir = judging_run()
    items = Path(
        json.loads((run_dir / "config.json").read_text(encoding="utf-8"))[
            "resolved_config"
        ]["items_path"]
    )
    # A valid items file whose passage was edited after the run.
    edited = items.read_text(encoding="utf-8").replace("Pili aliona", "Pili aliuza")
    items.write_text(edited, encoding="utf-8")

    result = runner.invoke(app, _judge_args(run_dir))

    # AC-008: stops and says why, before model setup, a judge call or any write.
    assert result.exit_code == 1
    assert "has changed since the run" in result.output
    assert judge_llm["setups"] == []
    assert judge_llm["judge"].calls == []
    assert not (run_dir / "judgments").exists()


def test_build_judge_llm_sets_up_fdllm_and_forwards_judge_calls(
    monkeypatch, tmp_path
) -> None:
    calls = []
    monkeypatch.setattr(
        cmd, "download_default_custom_models", lambda: calls.append(("download",))
    )
    monkeypatch.setattr(cmd, "_load_environment", lambda p: calls.append(("env", p)))
    monkeypatch.setattr(
        cmd, "_register_custom_models", lambda p: calls.append(("register", p))
    )
    monkeypatch.setattr(
        cmd, "validate_registered_models", lambda m: calls.append(("validate", m))
    )
    record = {"response_text": "{}", "tokens_used": 3}

    def fake_call_llm(prompt, model, **kwargs):
        calls.append(("call_llm", prompt, model, kwargs))
        return record

    monkeypatch.setattr(cmd, "call_llm", fake_call_llm)
    env, models = tmp_path / "x.env", tmp_path / "models.yaml"

    llm = cmd.build_judge_llm(
        JUDGE, env_path=env, custom_models_path=models, skip_models_download=False
    )

    assert calls == [
        ("download",),
        ("env", env),
        ("register", models),
        ("validate", [JUDGE]),
    ]
    schema = object()
    assert llm("Judge this.", model=JUDGE, max_tokens=99, response_schema=schema) is (
        record
    )
    assert calls[-1] == (
        "call_llm",
        "Judge this.",
        JUDGE,
        {
            "system_prompt": None,
            "max_tokens": 99,
            "should_log": False,
            "response_schema": schema,
        },
    )


def test_judge_pairs_with_an_unregistered_judge_model_exits_one_and_writes_nothing(
    runner, judging_run, models_file, tmp_path
) -> None:
    run_dir = judging_run()
    env = tmp_path / "empty.env"
    env.write_text("", encoding="utf-8")

    result = runner.invoke(
        app,
        _judge_args(
            run_dir,
            "--skip-models-download",
            "--custom-models-path",
            str(models_file),
            "--env-path",
            str(env),
        ),
    )

    assert result.exit_code == 1
    assert "not registered with FDLLM: judge-x" in result.output
    assert not (run_dir / "judgments").exists()
