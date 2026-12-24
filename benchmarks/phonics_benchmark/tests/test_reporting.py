"""Exercise normal-run reporting and saved-table plotting through the package API."""

import json
import shutil
import sys
from hashlib import sha256

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import typer
from phonics_benchmark import bootstrap, report_cli, reporting
from phonics_benchmark.hardware import minimum_scorable_items, report_hardware
from phonics_benchmark.plots import METRIC_SPECS, eligible_models, plot_leaderboard


@pytest.fixture
def ordinary_run(tmp_path):
    run = tmp_path / "example"
    (run / "responses").mkdir(parents=True)
    items = [
        {
            "benchmark_item_id": key,
            "content": "cat dog",
            "student_knowledge": "cat",
            "nondecodable_words": ["dog"],
        }
        for key in ("a", "b", "c")
    ]
    item_path = run / "items.jsonl"
    item_path.write_text("".join(json.dumps(row) + "\n" for row in items))
    config = {
        "run_id": "example",
        "language": "en",
        "models": ["complete", "partial", "failed", "absent"],
        "items_path": "items.jsonl",
        "items_sha256": sha256(item_path.read_bytes()).hexdigest(),
    }
    (run / "config.json").write_text(json.dumps({"resolved_config": config}))
    rows = [
        ("complete", "a", "success", '["dog"]'),
        ("complete", "b", "success", '["cat"]'),
        ("partial", "a", "success", '["dog"]'),
        ("failed", "a", "error", ""),
        ("failed", "b", "success", "I cannot answer this question."),
    ]
    responses = [
        dict(
            result_id=str(i),
            model=model,
            benchmark_item_id=key,
            call_status=status,
            output=output,
        )
        for i, (model, key, status, output) in enumerate(rows)
    ]
    (run / "responses/responses.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in responses)
    )
    return run


def test_reporting_includes_missing_items_and_all_configured_models(
    ordinary_run, tmp_path
):
    destination = tmp_path / "report"
    reporting.report_on_run(
        ordinary_run.name,
        ordinary_run.parent,
        output_dir=destination,
        n_bootstrap=40,
        min_coverage=0.5,
        inspect_sample_size=1,
        make_plots=False,
    )
    coverage = reporting.read_csv(destination / "coverage_by_model.csv").set_index(
        "model"
    )
    assert coverage.loc[
        "complete", ["scorable_items", "missing_responses"]
    ].tolist() == [2, 1]
    assert coverage.loc[
        "partial", ["scorable_items", "missing_responses"]
    ].tolist() == [1, 2]
    assert coverage.loc[
        "failed", ["call_failed", "parse_failed", "missing_responses"]
    ].tolist() == [1, 1, 1]
    assert coverage.loc[
        "absent", ["response_rows", "scorable_items", "missing_responses"]
    ].tolist() == [0, 0, 3]
    summary = reporting.read_csv(
        destination / "model_summary_all_scored.csv"
    ).set_index("model")
    assert summary.loc["complete", "pooled_f2"] == 0.5
    assert summary.loc["complete", "balanced_accuracy"] == 0.5
    assert summary.loc["complete", "adjusted_balanced_accuracy"] == 0
    assert (
        reporting.read_csv(destination / "bootstrap_ci.csv")
        .n_items_resampled.eq(3)
        .all()
    )
    assert reporting.read_csv(
        destination / "model_summary_eligible.csv"
    ).model.tolist() == ["complete"]
    assert (destination / "sampled_items_for_inspection.csv").is_file()
    assert not (ordinary_run / "artifact_manifest.json").exists()


def test_replot_reads_only_saved_tables(ordinary_run, tmp_path, monkeypatch):
    report = reporting.report_on_run(
        ordinary_run.name, ordinary_run.parent, n_bootstrap=20, make_plots=False
    )
    before = {p.name: p.read_bytes() for p in report.iterdir()}

    def forbidden(*args, **kwargs):
        pytest.fail("Replotting must not rescore responses or bootstrap")

    for name in (
        "load_run_responses",
        "add_per_item_confusion_matrix",
        "bootstrap_metric_cis",
        "summarize_balanced_accuracy",
    ):
        monkeypatch.setattr(reporting, name, forbidden)
    paths = reporting.plot_report(report, output_dir=tmp_path / "plots")
    assert len(paths) == 8
    assert all(path.stat().st_size for path in paths)
    assert before == {p.name: p.read_bytes() for p in report.iterdir()}


def test_every_metric_uses_same_full_target_item_draws(ordinary_run, monkeypatch):
    recorded = []
    original = bootstrap.item_bootstrap_draws

    def record(n_items, n_bootstrap, seed):
        draws = list(original(n_items, n_bootstrap, seed))
        recorded.append(np.array(draws))
        yield from draws

    monkeypatch.setattr(bootstrap, "item_bootstrap_draws", record)
    reporting.report_on_run(
        ordinary_run.name, ordinary_run.parent, n_bootstrap=25, seed=7, make_plots=False
    )
    assert len(recorded) == 2
    assert recorded[0].shape == (25, 3)
    np.testing.assert_array_equal(recorded[0], recorded[1])
    assert 2 in recorded[0]  # Target item c has no response from any model.


def test_no_bootstrap_removes_stale_interval_file(ordinary_run):
    report = reporting.report_on_run(
        ordinary_run.name, ordinary_run.parent, n_bootstrap=10, make_plots=False
    )
    reporting.report_on_run(
        ordinary_run.name, ordinary_run.parent, n_bootstrap=0, make_plots=False
    )
    assert not (report / "bootstrap_ci.csv").exists()
    summary = reporting.read_csv(report / "model_summary_all_scored.csv")
    assert summary.filter(regex="_ci_(low|high)$").isna().all().all()
    # Point-only plots must also work with explicitly absent intervals.
    assert len(reporting.plot_report(report)) == 8


@pytest.mark.parametrize(
    "total,counts,expected",
    [(991, [891, 892], [False, True]), (1000, [900, 901], [False, True])],
)
def test_eligibility_uses_strict_target_coverage(total, counts, expected):
    frame = pd.DataFrame(
        {
            "scorable_items": counts,
            "score": [0.9, 0.8],
            "ci_low": [0.7, 0.6],
            "ci_high": [0.95, 0.9],
        }
    )
    required = minimum_scorable_items(total, 700, 0.9)
    assert frame.scorable_items.ge(required).tolist() == expected
    pd.testing.assert_frame_equal(
        eligible_models(frame, required), frame.iloc[[1]].reset_index(drop=True)
    )


@pytest.mark.parametrize("metric", list(METRIC_SPECS))
def test_metric_labels_and_units_come_from_renderer_spec(metric):
    adjusted = metric == "adjusted_balanced_accuracy"
    frame = pd.DataFrame(
        {
            "display_name": ["A"],
            "score": [-40 if adjusted else 0.4],
            "ci_low": [-30 if adjusted else 0.3],
            "ci_high": [-20 if adjusted else 0.6],
            "provider": ["test"],
            "color": ["#376b94"],
            "n_items": [10],
            "expected_items": [10],
            "ci_level": [0.95],
            "n_bootstrap": [1000],
        }
    )
    fig = plot_leaderboard(frame, {"test": "#376b94"}, "english", metric=metric)
    try:
        ax = fig.axes[0]
        assert METRIC_SPECS[metric].label in ax.get_title(loc="left")
        assert ax.get_xlabel() == METRIC_SPECS[metric].axis_label
        assert ax.patches[0].get_width() == (-0.4 if adjusted else 0.4)
        if adjusted:
            assert ax.get_xlim()[0] < -0.4
    finally:
        plt.close(fig)


def test_hardware_report_supports_one_language_and_no_eligible_models(
    ordinary_run, tmp_path
):
    report = reporting.report_on_run(
        ordinary_run.name,
        ordinary_run.parent,
        n_bootstrap=10,
        min_items=100,
        make_plots=False,
    )
    metadata = tmp_path / "models.csv"
    pd.DataFrame(
        {
            "model_id": ["complete"],
            "display_name": ["Complete"],
            "provider": ["test"],
            "open": [False],
            "size": [1e9],
        }
    ).to_csv(metadata, index=False)
    destination = tmp_path / "hardware"
    report_hardware([report], metadata, destination)
    audit = reporting.read_csv(
        destination / "pooled_f2/hardware_tiers_english_audit.csv"
    )
    assert len(audit) == 4
    assert not audit.included.any()


def test_display_metadata_preserves_known_aliases_and_defaults_for_new_models():
    from pathlib import Path

    from phonics_benchmark.hardware import assign_hardware, load_metadata

    metadata = Path(__file__).parents[1] / "scripts/f2_plot_metadata"
    specs = load_metadata(metadata / "models.csv")
    assert specs["qwen3-8b-alibaba"]["size"] == 8e9
    assert (
        assign_hardware(specs["qwen3-8b-alibaba"])["hardware_tier"] == "Mobile + Tablet"
    )
    display, colors = reporting.display_metadata(
        ["qwen3-8b-alibaba", "new-model"], metadata
    )
    display = display.set_index("model")
    assert (
        display.loc["qwen3-8b-alibaba", "display_name"]
        == specs["qwen3-8b-alibaba"]["display_name"]
    )
    assert display.loc["new-model", "display_name"] == "new-model"
    assert display.loc["new-model", "color"] == colors["Unspecified"]


# --- Invalid runs: each must stop with a clear error rather than be scored. ---


def edit_config(run, **changes):
    """Overwrite fields of the run's saved configuration."""
    path = run / "config.json"
    snapshot = json.loads(path.read_text())
    snapshot["resolved_config"].update(changes)
    path.write_text(json.dumps(snapshot))


def edit_rows(path, change):
    """Apply ``change`` to the list of rows in a JSONL file."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(row) + "\n" for row in change(rows)))


def score(run, **options):
    """Score a run with the slow parts (bootstrap, plots) off by default."""
    options = {"n_bootstrap": 0, "make_plots": False} | options
    return reporting.report_on_run(run.name, run.parent, **options)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"n_bootstrap": -1}, "Invalid bootstrap"),
        ({"ci_level": 1}, "Invalid bootstrap"),
        ({"inspect_sample_size": 0}, "must be positive"),
    ],
)
def test_invalid_scoring_options_are_rejected(ordinary_run, options, message):
    with pytest.raises(ValueError, match=message):
        score(ordinary_run, **options)


@pytest.mark.parametrize(
    "damage, message",
    [
        (shutil.rmtree, "does not exist"),
        (lambda run: shutil.rmtree(run / "responses"), "no responses/"),
        (lambda run: (run / "config.json").unlink(), "Missing"),
        (lambda run: (run / "items.jsonl").unlink(), "no longer exists"),
        (lambda run: (run / "responses/responses.jsonl").unlink(), "No responses"),
        (lambda run: (run / "responses/responses.jsonl").write_text(""), "was empty"),
    ],
    ids=["run", "responses-dir", "config", "items", "responses", "empty-responses"],
)
def test_missing_run_files_are_reported(ordinary_run, damage, message):
    damage(ordinary_run)
    with pytest.raises(typer.BadParameter, match=message):
        score(ordinary_run)


@pytest.mark.parametrize(
    "filename, change, message",
    [
        ("items.jsonl", lambda rows: rows + rows[:1], "unique target item IDs"),
        (
            "responses/responses.jsonl",
            lambda rows: [rows[0] | {"benchmark_item_id": "unknown"}],
            "Unknown item IDs",
        ),
        (
            "responses/responses.jsonl",
            lambda rows: rows + [rows[0] | {"result_id": "again"}],
            "Duplicate scored",
        ),
        (
            "responses/responses.jsonl",
            lambda rows: [row for row in rows if row["model"] == "failed"],
            "Nothing to score",
        ),
    ],
    ids=["duplicate-item", "unknown-item", "duplicate-response", "all-failed"],
)
def test_inconsistent_run_data_is_rejected(ordinary_run, filename, change, message):
    edit_rows(ordinary_run / filename, change)
    with pytest.raises(ValueError, match=message):
        score(ordinary_run)


def test_changed_items_file_warns_but_still_scores(ordinary_run, capsys):
    edit_config(ordinary_run, items_sha256="0" * 64)
    assert score(ordinary_run).is_dir()
    assert "has changed since this run" in capsys.readouterr().err


def test_gold_provenance_is_summarized_and_must_match_items(ordinary_run):
    provenance = ordinary_run / "item_provenance.jsonl"
    rows = [
        {"benchmark_item_id": key, "gold_status": status}
        for key, status in (("a", "updated"), ("b", "updated"), ("c", "original"))
    ]
    provenance.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = json.loads((score(ordinary_run) / "report_config.json").read_text())
    assert config["gold_note"] == "English gold: 1 original items; 2 updated items."
    edit_rows(provenance, lambda rows: rows[:-1])
    with pytest.raises(ValueError, match="provenance disagrees"):
        score(ordinary_run)


# --- Command line: run the real parsers and check the files they produce. ---


@pytest.fixture
def metadata_dir(tmp_path):
    """Display and hardware metadata covering every model in ``ordinary_run``."""
    directory = tmp_path / "metadata"
    directory.mkdir()
    models = ["complete", "partial", "failed", "absent"]
    pd.DataFrame(
        {
            "model_id": models,
            "display_name": [model.title() for model in models],
            "provider": "test",
            "open": True,
            "size": 1e9,
        }
    ).to_csv(directory / "models.csv", index=False)
    pd.DataFrame({"provider": ["test"], "color": ["#123456"]}).to_csv(
        directory / "providers.csv", index=False
    )
    return directory


@pytest.fixture
def kiswahili_run(ordinary_run):
    """A second run, in another language so hardware reports can combine them."""
    run = ordinary_run.with_name("second")
    shutil.copytree(ordinary_run, run)
    edit_config(run, run_id="second", language="sw")
    return run


def run_cli(monkeypatch, command, *arguments):
    """Call a command-line entry point as if from the shell."""
    monkeypatch.setattr(sys, "argv", ["report", *map(str, arguments)])
    command()


def test_cli_scores_run_id_with_requested_options(ordinary_run, monkeypatch, capsys):
    run_cli(
        monkeypatch,
        report_cli.main,
        *("--run-id", ordinary_run.name, "--output-root", ordinary_run.parent),
        *("--n-bootstrap", 5, "--seed", 3, "--ci-level", 0.8),
        *("--min-items", 2, "--no-plots"),
    )
    report = ordinary_run / "report"
    assert f"Report: {report.resolve()}" in capsys.readouterr().out
    config = json.loads((report / "report_config.json").read_text())
    assert (config["n_bootstrap"], config["seed"], config["ci_level"]) == (5, 3, 0.8)
    eligible = reporting.read_csv(report / "model_summary_eligible.csv")
    assert eligible.model.tolist() == ["complete"]
    assert not list(report.glob("*.png"))


def test_cli_combines_runs_and_exports_hardware_tiers(
    ordinary_run, kiswahili_run, metadata_dir, tmp_path, monkeypatch
):
    output = tmp_path / "combined"
    run_cli(
        monkeypatch,
        report_cli.main,
        *("--run-dir", ordinary_run, "--run-dir", kiswahili_run),
        *("--output-dir", output, "--metadata", metadata_dir),
        *("--n-bootstrap", 5, "--hardware-tiers", "--top-n", 1, "--no-plots"),
    )
    combined = reporting.read_csv(output / "model_summary_all_scored.csv")
    assert set(zip(combined.run_id, combined.model, strict=True)) == {
        (run, model)
        for run in ("example", "second")
        for model in ("complete", "partial")
    }
    assert set(combined.display_name) == {"Complete", "Partial"}
    index = (output / "README.md").read_text()
    assert "(example/README.md)" in index and "(second/README.md)" in index
    for language in ("english", "kiswahili"):
        audit = reporting.read_csv(
            output / f"hardware_tiers/pooled_f2/hardware_tiers_{language}_audit.csv"
        )
        assert audit.included.sum() == 2


def test_plot_cli_redraws_reports_into_separate_directories(
    ordinary_run, kiswahili_run, metadata_dir, tmp_path, monkeypatch
):
    # Reports need distinct directory names to share one output directory.
    reports = [
        score(run, output_dir=tmp_path / "reports" / run.name)
        for run in (ordinary_run, kiswahili_run)
    ]
    # Drawing is covered above; here check only what the command asks for.
    drawn, hardware = [], []
    monkeypatch.setattr(
        report_cli,
        "plot_report",
        lambda report, output_dir: drawn.append((report, output_dir)),
    )
    monkeypatch.setattr(
        "phonics_benchmark.hardware.report_hardware",
        lambda *args, **kwargs: hardware.append((args, kwargs)),
    )
    output, models = tmp_path / "plots", metadata_dir / "models.csv"
    run_cli(
        monkeypatch,
        report_cli.plot_main,
        *("--report-dir", reports[0], "--report-dir", reports[1]),
        *("--output-dir", output, "--hardware-metadata", models, "--top-n", 3),
    )
    assert drawn == [
        (reports[0], output / "example"),
        (reports[1], output / "second"),
    ]
    assert hardware == [((reports, models, output / "hardware_tiers"), {"top_n": 3})]


@pytest.mark.parametrize(
    "command, arguments, message",
    [
        (report_cli.main, [], "required"),
        (report_cli.main, ["--run-id", "a", "--run-id", "a"], "must be distinct"),
        (
            report_cli.main,
            ["--run-dir", "x/a", "--run-dir", "y/a", "--output-dir", "out"],
            "distinct names",
        ),
        (report_cli.main, ["--run-id", "a", "--hardware-tiers"], "requires --metadata"),
        (report_cli.main, ["--run-id", "a", "--top-n", "0"], "must be positive"),
        (
            report_cli.plot_main,
            ["--report-dir", "a", "--hardware-metadata", "models.csv"],
            "requires --output-dir",
        ),
        (report_cli.plot_main, ["--report-dir", "a", "--top-n", "0"], "positive"),
        (
            report_cli.plot_main,
            ["--report-dir", "x/a", "--report-dir", "y/a", "--output-dir", "out"],
            "distinct names",
        ),
    ],
)
def test_cli_rejects_conflicting_arguments(
    command, arguments, message, monkeypatch, capsys
):
    with pytest.raises(SystemExit) as error:
        run_cli(monkeypatch, command, *arguments)
    assert error.value.code == 2
    # argparse wraps long messages, so compare with whitespace collapsed.
    assert message in " ".join(capsys.readouterr().err.split())
