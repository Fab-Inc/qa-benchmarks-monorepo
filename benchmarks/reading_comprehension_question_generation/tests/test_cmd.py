"""
``create-experiment``, ``run-experiment``, ``upload-results`` and ``fetch-results``
are thin wrappers around a ``fab-bench`` subprocess: these tests replace
``cmd.run_fab_bench`` with a fake that records the argv it was called with and
returns a controllable exit code, so no real subprocess, provider, network, or GCS
call is made. ``extract-pairs`` runs for real against a fab-bench-shaped experiment
folder written by the ``write_run_dir`` fixture.
"""

import json
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest
from reading_comprehension_question_generation import cmd
from reading_comprehension_question_generation.cmd import app
from typer.testing import CliRunner

THREE = json.dumps([{"question": f"Q{i}?", "answers": [f"A{i}"]} for i in (1, 2, 3)])


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture()
def models_file(tmp_path: Path) -> Path:
    """A ``custom_models.yaml``; used only by the judge-pairs tests below."""
    path = tmp_path / "custom_models.yaml"
    path.write_text(
        json.dumps({"provider-a": {"models": {"model-a": {}}}}), encoding="utf-8"
    )
    return path


@pytest.fixture()
def fake_run_fab_bench(monkeypatch) -> tuple[list[list[str]], dict]:
    """Replace ``cmd.run_fab_bench`` with a fake that records argv and never shells out.

    Returns ``(calls, state)``: ``calls`` collects each invocation's argv list;
    ``state["exit_code"]`` (default 0) is what the fake returns next.
    """
    calls: list[list[str]] = []
    state = {"exit_code": 0}

    def fake(args: list[str]) -> int:
        calls.append(list(args))
        return state["exit_code"]

    monkeypatch.setattr(cmd, "run_fab_bench", fake)
    return calls, state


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

    # Invoked with no subcommand, setup() prints the help and exits 0 (not an error).
    assert "Usage:" in runner.invoke(app).output
    monkeypatch.setattr(sys, "argv", ["rcqg", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        cmd.main()
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    for command in (
        "create-experiment",
        "run-experiment",
        "extract-pairs",
        "judge-pairs",
        "upload-results",
        "fetch-results",
    ):
        assert command in help_text


def test_create_experiment_builds_fab_bench_argv_and_forwards_the_exit_code(
    runner, fake_run_fab_bench
) -> None:
    calls, state = fake_run_fab_bench

    minimal = runner.invoke(
        app,
        [
            "create-experiment",
            "--inputs",
            "data/english/inputs.jsonl",
            "--dest",
            "outputs/exp",
            "--max-tokens",
            "1000",
        ],
    )

    assert minimal.exit_code == 0, minimal.output
    assert calls == [
        [
            "create-experiment",
            "--inputs",
            "data/english/inputs.jsonl",
            "--dest",
            "outputs/exp",
            "--benchmark",
            cmd.BENCHMARK_NAME,
            "--max-tokens",
            "1000",
        ]
    ]

    calls.clear()
    state["exit_code"] = 2
    full = runner.invoke(
        app,
        [
            "create-experiment",
            "--inputs",
            "in.jsonl",
            "--dest",
            "gs://bucket/exp",
            "--max-tokens",
            "none",
            "--experiment-id",
            "exp-1",
            "--copy-images",
            "--dry-run",
        ],
    )

    assert full.exit_code == 2
    assert calls == [
        [
            "create-experiment",
            "--inputs",
            "in.jsonl",
            "--dest",
            "gs://bucket/exp",
            "--benchmark",
            cmd.BENCHMARK_NAME,
            "--max-tokens",
            "none",
            "--experiment-id",
            "exp-1",
            "--copy-images",
            "--dry-run",
        ]
    ]


def test_run_experiment_builds_fab_bench_argv_and_forwards_the_exit_code(
    runner, fake_run_fab_bench
) -> None:
    calls, state = fake_run_fab_bench

    minimal = runner.invoke(app, ["run-experiment", "--config", "run.json"])

    assert minimal.exit_code == 0, minimal.output
    assert calls == [["run", "--config", "run.json"]]

    calls.clear()
    state["exit_code"] = 1
    full = runner.invoke(
        app,
        [
            "run-experiment",
            "--config",
            "run.json",
            "--retry-errors",
            "--model-workers",
            "3",
            "--dry-run",
        ],
    )

    assert full.exit_code == 1
    assert calls == [
        [
            "run",
            "--config",
            "run.json",
            "--retry-errors",
            "--model-workers",
            "3",
            "--dry-run",
        ]
    ]

    calls.clear()
    state["exit_code"] = 0
    forced = runner.invoke(app, ["run-experiment", "--config", "run.json", "--force"])

    assert forced.exit_code == 0, forced.output
    assert calls == [["run", "--config", "run.json", "--force"]]


def test_upload_results_requires_an_existing_source_and_forwards_the_exit_code(
    runner, fake_run_fab_bench, tmp_path
) -> None:
    calls, state = fake_run_fab_bench
    source = tmp_path / "exp"
    source.mkdir()

    ok = runner.invoke(
        app, ["upload-results", "--source", str(source), "--dest", "gs://bucket/exp"]
    )

    assert ok.exit_code == 0, ok.output
    assert calls == [["upload-experiment", str(source), "gs://bucket/exp"]]

    calls.clear()
    state["exit_code"] = 1
    failed = runner.invoke(
        app, ["upload-results", "--source", str(source), "--dest", "gs://bucket/exp"]
    )

    assert failed.exit_code == 1
    assert calls == [["upload-experiment", str(source), "gs://bucket/exp"]]

    calls.clear()
    missing = runner.invoke(
        app,
        [
            "upload-results",
            "--source",
            str(tmp_path / "does-not-exist"),
            "--dest",
            "gs://bucket/exp",
        ],
    )

    assert missing.exit_code != 0 and missing.exit_code != 1
    assert calls == []  # the missing-source call never reached run_fab_bench


def test_fetch_results_builds_fab_bench_argv_and_forwards_the_exit_code(
    runner, fake_run_fab_bench, tmp_path
) -> None:
    calls, state = fake_run_fab_bench
    dest = tmp_path / "local"

    minimal = runner.invoke(
        app, ["fetch-results", "--experiment", "gs://bucket/exp", "--dest", str(dest)]
    )

    assert minimal.exit_code == 0, minimal.output
    assert calls == [
        ["fetch-results", "--experiment", "gs://bucket/exp", "--dest", str(dest)]
    ]

    calls.clear()
    state["exit_code"] = 3
    with_model = runner.invoke(
        app,
        [
            "fetch-results",
            "--experiment",
            "gs://bucket/exp",
            "--dest",
            str(dest),
            "--model",
            "model-a",
        ],
    )

    assert with_model.exit_code == 3
    assert calls == [
        [
            "fetch-results",
            "--experiment",
            "gs://bucket/exp",
            "--dest",
            str(dest),
            "--model",
            "model-a",
        ]
    ]


def test_extract_pairs_reports_parse_problems_and_still_exits_zero(
    runner, tmp_path, write_run_dir
) -> None:
    experiment_dir = write_run_dir(
        tmp_path,
        {
            "good": [{"benchmark_item_id": "i-1", "output": THREE}],
            "bad": [{"benchmark_item_id": "i-1", "output": "no json"}],
        },
    )
    items_path = experiment_dir / "items.jsonl"

    result = runner.invoke(
        app,
        [
            "extract-pairs",
            "--experiment-dir",
            str(experiment_dir),
            "--items-path",
            str(items_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "good: 1 response(s), 3 pair(s); ok=1" in result.output
    assert "bad: 1 response(s), 0 pair(s); parse_failed=1" in result.output
    for name in ("pairs.jsonl", "response_status.jsonl", "extraction_summary.json"):
        assert (experiment_dir / name).is_file()


def test_extract_pairs_for_an_experiment_without_responses_is_a_readable_error(
    runner, tmp_path
) -> None:
    experiment_dir = tmp_path / "exp"
    experiment_dir.mkdir()
    items_path = tmp_path / "items.jsonl"
    items_path.write_text("", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "extract-pairs",
            "--experiment-dir",
            str(experiment_dir),
            "--items-path",
            str(items_path),
        ],
    )

    assert result.exit_code == 1
    assert "No response files found" in result.output
    assert "Traceback" not in result.output


def test_extract_pairs_warns_when_the_items_file_is_stale(
    runner, tmp_path, write_run_dir
) -> None:
    experiment_dir = write_run_dir(
        tmp_path,
        {"m": [{"benchmark_item_id": "i-1", "output": THREE}]},
        inputs_sha256="not-the-current-hash",
    )
    items_path = experiment_dir / "items.jsonl"

    result = runner.invoke(
        app,
        [
            "extract-pairs",
            "--experiment-dir",
            str(experiment_dir),
            "--items-path",
            str(items_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "WARNING: the items file has changed since the experiment" in result.output


def test_extract_pairs_reports_the_total_count_with_no_pair_range(
    runner, tmp_path, write_run_dir
) -> None:
    items = tmp_path / "items.jsonl"
    items.write_text(
        json.dumps(
            {
                "benchmark_item_id": "i-1",
                "text_content": "A passage.",
                "language": "English",
                "grade": 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    experiment_dir = write_run_dir(
        tmp_path,
        {
            "m": [
                {"benchmark_item_id": "i-1", "output": THREE},
                {"benchmark_item_id": "zz", "output": THREE},
            ]
        },
        items_path=items,
    )

    result = runner.invoke(
        app,
        [
            "extract-pairs",
            "--experiment-dir",
            str(experiment_dir),
            "--items-path",
            str(items),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "1 response(s) have no pair range" in result.output
    assert "status_detail" in result.output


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


def _judge_args(run_dir: Path, items_path: Path, *extra: str) -> list[str]:
    return [
        "judge-pairs",
        "--run-dir",
        str(run_dir),
        "--items-path",
        str(items_path),
        "--judge-model",
        JUDGE,
        *extra,
    ]


def _tree_bytes(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_judge_pairs_resolves_run_dir_from_run_id_and_output_dir_or_errors_with_neither(
    runner, judging_run, judge_llm
) -> None:
    """``judge-pairs``'s own ``--run-id``/``--output-dir``/``--run-dir`` plumbing
    (``cmd._resolve_run_dir``), unrelated to the fab-bench field rename above."""
    run_dir, items_path = judging_run()

    via_run_id = runner.invoke(
        app,
        [
            "judge-pairs",
            "--run-id",
            run_dir.name,
            "--output-dir",
            str(run_dir.parent),
            "--items-path",
            str(items_path),
            "--judge-model",
            JUDGE,
        ],
    )
    assert via_run_id.exit_code == 0, via_run_id.output

    neither = runner.invoke(
        app, ["judge-pairs", "--items-path", str(items_path), "--judge-model", JUDGE]
    )
    assert neither.exit_code == 1
    assert "give --run-dir, or --run-id with --output-dir" in neither.output


def test_judge_pairs_writes_a_per_model_summary_and_prints_it(
    runner, judging_run, judge_llm
) -> None:
    run_dir, items_path = judging_run()

    result = runner.invoke(app, _judge_args(run_dir, items_path, "--workers", "2"))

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
        "experiment_id", "judge_model", "rubrics", "items_file", "passage_missing",
        "models",
    ]  # fmt: skip
    assert summary["experiment_id"] == "jrun"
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
    run_dir, items_path = judging_run()
    before = _tree_bytes(run_dir)

    result = runner.invoke(app, _judge_args(run_dir, items_path))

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
    run_dir, items_path = judging_run()
    judge_llm["judge"].fail = {"set_coverage"}

    result = runner.invoke(app, _judge_args(run_dir, items_path))

    # AC-010: failed judge calls do not stop the run or fail the command.
    assert result.exit_code == 0, result.output
    assert "2 failed" in result.output
    assert "2 set(s) judged (2 with failed sections), mean set score n/a" in (
        result.output
    )


def test_judge_pairs_on_a_run_without_pairs_jsonl_is_a_readable_error(
    runner, judging_run, judge_llm
) -> None:
    run_dir, items_path = judging_run()
    (run_dir / "pairs.jsonl").unlink()

    result = runner.invoke(app, _judge_args(run_dir, items_path))

    # AC-011: names the file and problem, non-zero exit, no traceback.
    assert result.exit_code == 1
    assert "ERROR: Cannot read" in result.output
    assert str(run_dir / "pairs.jsonl") in result.output
    assert "Traceback" not in result.output
    assert judge_llm["setups"] == []


def test_judge_pairs_stops_before_any_judge_call_when_the_items_file_changed(
    runner, judging_run, judge_llm
) -> None:
    run_dir, items_path = judging_run()
    # A valid items file whose passage was edited after the experiment was created.
    edited = items_path.read_text(encoding="utf-8").replace(
        "Pili aliona", "Pili aliuza"
    )
    items_path.write_text(edited, encoding="utf-8")

    result = runner.invoke(app, _judge_args(run_dir, items_path))

    # AC-008: stops and says why, before model setup, a judge call or any write.
    # Unlike extract-pairs's own re-rendered-hash check, a mismatch stays fatal for
    # the judge (user decision).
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
    run_dir, items_path = judging_run()
    env = tmp_path / "empty.env"
    env.write_text("", encoding="utf-8")

    result = runner.invoke(
        app,
        _judge_args(
            run_dir,
            items_path,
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
