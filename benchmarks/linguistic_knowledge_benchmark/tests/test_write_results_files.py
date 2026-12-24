"""Tests for scripts/write_results_files.py, loaded by path since scripts/ is
not a package. Delete together with that script."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from fab_benchmark_publisher.results_files import METRIC_COLUMNS, RESPONSE_COLUMNS
from linguistic_knowledge_benchmark import shared_utils

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "write_results_files.py"
spec = importlib.util.spec_from_file_location("write_results_files", SCRIPT)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

BENCHMARK = {
    "benchmark_slug": "LK-en",
    "language": "english",
    "experiment": "test-4-items",
    "judged_pass": script.JUDGED_FALLBACK_DIR_NAME,
}


def judged_file_name(model: str) -> str:
    """The judged CSV name the script expects for `model`."""
    return f"{script.JUDGED_FILE_PREFIX}{model}.csv"


def default_judged_dir() -> Path:
    """BENCHMARK's judged folder, under the cache the fixture points shared_utils at."""
    return (
        shared_utils.experiment_dir(BENCHMARK["language"], BENCHMARK["experiment"])
        / BENCHMARK["judged_pass"]
    )


# (is_correct, is_correct_fallback, call_status) per model, 4 questions each.
# None = no verdict.
#   model-a: the fallback judge flips question 3 to correct -> 3/4 = 75.0
#   model-b: question 2 bad format, question 4 call error -> 1/2 = 50.0
#   model-old: not in the model list (EVAL_MODELS) -> left out
ROWS_BY_MODEL = {
    "model-a": ([True, True, False, False], [None, None, True, None], ["success"] * 4),
    "model-b": (
        [True, None, False, None],
        [None, None, None, None],
        ["success"] * 3 + ["error"],
    ),
    "model-old": ([True] * 4, [None] * 4, ["success"] * 4),
}
# model-new is listed but was never judged in this experiment.
LISTED_MODELS = {"model-a": "A", "model-b": "B", "model-new": "New"}

ACCURACY = {
    "metric_slug": "accuracy",
    "display_name": "Accuracy",
    "unit": "%",
    "is_higher_better": True,
    "aggregation_type": "mean",
    "null_values_included": False,
    "null_meaning": "No verdict, or the call failed. Left out.",
    "value_range": [0, 100],
    "displayed_decimal_places": 1,
    "ci_level": 0.95,
    "ci_method": None,
}
LK_EN = {
    "benchmark_slug": "LK-en",
    "display_name_short": "LK English",
    "items_version": "v1",
    "n_items": 4,
    "subsets": [],
    "metrics": ["accuracy"],
}


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    """A temporary cache with ROWS_BY_MODEL judged and a results config; the script
    is pointed at them. Returns (tmp_path, config)."""
    monkeypatch.setattr(shared_utils, "CACHE_BASE_DIR", tmp_path / "cache")
    monkeypatch.setattr(script, "EVAL_MODELS", LISTED_MODELS)
    monkeypatch.setattr(script, "BENCHMARKS", [BENCHMARK])
    judged_dir = default_judged_dir()
    judged_dir.mkdir(parents=True)
    for model, (is_correct, fallback, call_status) in ROWS_BY_MODEL.items():
        pd.DataFrame(
            {
                "question_id": [1, 2, 3, 4],
                "domain": ["D1", "D1", "D2", "D2"],
                "latency": [1.0, 2.0, 3.0, 10.0],
                "total_tokens": [110, 120, 130, None],
                "completion_tokens": [10, 20, 30, None],
                "reasoning_tokens": [4, 0, 6, None],
                "call_status": call_status,
                "retry_count": [0, 0, 2, 0],
                "is_correct": is_correct,
                "is_correct_fallback": fallback,
            }
        ).to_csv(judged_dir / judged_file_name(model), index=False)

    config = tmp_path / "results_config.json"
    write_config(config, LK_EN)
    return tmp_path, config


def write_config(config: Path, benchmark: dict) -> None:
    """Write a results config holding ACCURACY and `benchmark`."""
    config.write_text(
        json.dumps(
            {"schema_version": "1.0", "metrics": [ACCURACY], "benchmarks": [benchmark]}
        )
    )


def run(tmp_path, config, *extra):
    """Run the script on the fixture inputs (plus `extra` arguments) and return the
    LK-en output folder."""
    script.main(["--config", str(config), "--out-root", str(tmp_path / "out"), *extra])
    return tmp_path / "out" / "linguistic-knowledge" / "LK-en"


def read_csv(outdir: Path, name: str) -> pd.DataFrame:
    """One LK-en CSV written to `outdir`, empty cells read as NaN."""
    return pd.read_csv(
        outdir / f"LK-en_{name}.csv", keep_default_na=False, na_values=[""]
    )


def test_writes_the_three_files(inputs) -> None:
    """The metadata is the config's benchmark entry with its metrics' definitions
    and the experiment found in the data."""
    outdir = run(*inputs)

    assert sorted(p.name for p in outdir.iterdir()) == [
        "LK-en_metadata.json",
        "LK-en_metric_data.csv",
        "LK-en_response_data.csv",
    ]
    meta = json.loads((outdir / "LK-en_metadata.json").read_text())
    assert meta == {
        "schema_version": "1.0",
        **{k: v for k, v in LK_EN.items() if k != "metrics"},
        "metrics": [ACCURACY],
        "experiments": [{"experiment_slug": "test-4-items"}],
    }


def test_metric_data_comes_from_the_judged_files(inputs, capsys) -> None:
    """Accuracy of listed models only: bad format and call errors are nulls, left
    out; the mismatches with the model list are reported."""
    metric_data = read_csv(run(*inputs), "metric_data")

    assert list(metric_data.columns) == METRIC_COLUMNS
    assert set(metric_data["benchmark_metric_slug"]) == {"LK-en-accuracy"}
    assert set(metric_data["experiment_slug"]) == {"test-4-items"}
    assert metric_data["subset_key"].isna().all()  # overall only
    assert metric_data[
        ["model_slug", "metric_value", "n_items_counted", "n_items_null"]
    ].values.tolist() == [
        ["model-a", 75.0, 4, 0],
        ["model-b", 50.0, 2, 2],
    ]

    out = capsys.readouterr().out
    assert "not judged here: model-new" in out
    assert f"not in {script.MODELS_LIST_YAML.name} (left out): model-old" in out


def test_excluded_models_are_left_out(inputs, monkeypatch, capsys) -> None:
    """A model in EXCLUDED_MODELS is not published, even when listed and judged, and
    is not reported as a mismatch."""
    excluded = "deepseek-v4.1-flash-1017"
    assert excluded in script.EXCLUDED_MODELS
    monkeypatch.setitem(LISTED_MODELS, excluded, "Excluded")
    src = default_judged_dir() / judged_file_name("model-a")
    (default_judged_dir() / judged_file_name(excluded)).write_bytes(src.read_bytes())

    metric_data = read_csv(run(*inputs), "metric_data")

    assert list(metric_data["model_slug"]) == ["model-a", "model-b"]
    assert excluded not in capsys.readouterr().out


def test_response_data_holds_calls_tokens_and_latency(inputs) -> None:
    """input = total - completion, output = completion, answer = output - reasoning;
    totals and means are over the items with a value."""
    response_data = read_csv(run(*inputs), "response_data")

    assert list(response_data.columns) == RESPONSE_COLUMNS
    model_b = response_data.set_index("model_slug").loc["model-b"]
    assert model_b["n_items"] == 4
    assert model_b["n_call_errors"] == 1
    assert (model_b["n_items_retried"], model_b["n_retries_total"]) == (1, 2)
    assert (model_b["input_tokens_total"], model_b["input_tokens_mean"]) == (300, 100)
    assert (model_b["output_tokens_total"], model_b["output_tokens_mean"]) == (60, 20)
    assert (model_b["reasoning_tokens_total"], model_b["reasoning_tokens_mean"]) == (
        10,
        pytest.approx(10 / 3),
    )
    assert (model_b["answer_tokens_total"], model_b["answer_tokens_mean"]) == (
        50,
        pytest.approx(50 / 3),
    )
    assert (model_b["latency_s_total"], model_b["latency_s_median"]) == (16.0, 2.5)


def test_config_subsets_add_rows(inputs) -> None:
    """A "domain" subset in the config adds a row per (domain, model) after the
    overall rows."""
    tmp_path, config = inputs
    domains = [{"value": d, "display_name": d} for d in ("D1", "D2")]
    write_config(
        config,
        {
            **LK_EN,
            "subsets": [
                {
                    "subset_key": "domain",
                    "display_name": "Domain",
                    "subsets_overlap": False,
                    "values": domains,
                }
            ],
        },
    )
    metric_data = read_csv(run(tmp_path, config), "metric_data")

    # model-a: D1 2/2; D2 1/2 (fallback). model-b: D1 1/1 (q2 bad format); D2 0/1
    assert metric_data[["subset_value", "model_slug", "metric_value"]].fillna(
        ""
    ).values.tolist() == [
        ["", "model-a", 75.0],
        ["", "model-b", 50.0],
        ["D1", "model-a", 100.0],
        ["D1", "model-b", 100.0],
        ["D2", "model-a", 50.0],
        ["D2", "model-b", 0.0],
    ]


def test_wrong_item_count_stops_the_run(inputs) -> None:
    """The judged files must hold the config's n_items items."""
    tmp_path, config = inputs
    write_config(config, {**LK_EN, "n_items": 137})
    with pytest.raises(ValueError, match="4 items in the data, n_items is 137"):
        run(tmp_path, config)


def test_judged_dir_override_sets_the_experiment(inputs) -> None:
    """--judged-dir reads another folder, and experiment_slug follows it."""
    tmp_path, config = inputs
    other = (
        shared_utils.experiment_dir("english", "rerun-2")
        / script.JUDGED_FALLBACK_DIR_NAME
    )
    other.mkdir(parents=True)
    src = default_judged_dir() / judged_file_name("model-a")
    (other / src.name).write_bytes(src.read_bytes())

    metric_data = read_csv(
        run(tmp_path, config, "--judged-dir", "LK-en", str(other)), "metric_data"
    )

    assert set(metric_data["experiment_slug"]) == {"rerun-2"}
    assert list(metric_data["model_slug"]) == ["model-a"]


@pytest.mark.parametrize(
    "override", [["XX-zz", "some/folder"], ["LK-en"]], ids=["unknown", "no folder"]
)
def test_bad_judged_dir_override_is_rejected(inputs, override, capsys) -> None:
    """An unknown benchmark or a missing folder in --judged-dir is a usage error."""
    with pytest.raises(SystemExit):
        run(*inputs, "--judged-dir", *override)
    assert "--judged-dir" in capsys.readouterr().err


def test_missing_judged_folder_stops_the_run(inputs) -> None:
    """A judged folder that does not exist stops the run with 'no judged model'."""
    tmp_path, config = inputs
    missing = (
        shared_utils.experiment_dir("english", "nope") / script.JUDGED_FALLBACK_DIR_NAME
    )

    with pytest.raises(SystemExit, match="no judged model"):
        run(tmp_path, config, "--judged-dir", "LK-en", str(missing))
