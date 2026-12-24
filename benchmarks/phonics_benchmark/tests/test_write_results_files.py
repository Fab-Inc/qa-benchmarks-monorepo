"""Tests for scripts/write_results_files.py (TEMPORARY, see its docstring): DA
summaries -> the 3 files. Loaded by path since scripts/ is not a package."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from fab_benchmark_publisher import results_files

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "write_results_files.py"
spec = importlib.util.spec_from_file_location("da_write_results_files", SCRIPT)
da_results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(da_results)

DA_CONFIG = da_results.DEFAULT_CONFIG

# Two models of a 10-item run: model-b has 1 failed call and 1 unparsable response.
SUMMARY = pd.DataFrame(
    {
        "model": ["model-b", "model-a"],
        "expected_items": [10, 10],
        "n_scorable": [8, 10],
        "call_failed": [1, 0],
        "adjusted_balanced_accuracy": [50.0, 90.0],
        "adjusted_balanced_accuracy_ci_low": [40.0, 85.0],
        "adjusted_balanced_accuracy_ci_high": [60.0, 95.0],
        "recall": [0.7, 0.95],
        "recall_ci_low": [0.6, 0.9],
        "recall_ci_high": [0.8, 1.0],
        "specificity": [0.8, 0.95],
        "specificity_ci_low": [0.7, 0.9],
        "specificity_ci_high": [0.9, 1.0],
    }
)


@pytest.fixture
def written(tmp_path):
    """DA-en's three files written from SUMMARY with the repo's DA config."""
    config = results_files.load_results_config(DA_CONFIG)
    metric_slugs = config["benchmarks"][0]["metrics"]
    metric_data, response_data = da_results.rows_from_summary(
        SUMMARY, "DA-en", "run-1", metric_slugs
    )
    return results_files.write_aggregated_files(
        config, "DA-en", metric_data, response_data, tmp_path
    )


def test_metric_data_copies_the_summary(written) -> None:
    """One row per model with the config's metric, its CI and item counts."""
    metric_data = pd.read_csv(written[1], keep_default_na=False, na_values=[""])
    assert list(metric_data.columns) == results_files.METRIC_COLUMNS
    assert metric_data[
        ["model_slug", "benchmark_metric_slug", "metric_value", "metric_ci_low"]
    ].values.tolist() == [
        ["model-a", "DA-en-adjusted-balanced-accuracy", 90.0, 85.0],
        ["model-b", "DA-en-adjusted-balanced-accuracy", 50.0, 40.0],
    ]
    assert list(metric_data["n_items_counted"]) == [10, 8]
    assert list(metric_data["n_items_null"]) == [0, 2]


def test_recall_and_specificity_are_rescaled_to_percent() -> None:
    """Metrics from 0-1 columns are written in %, in the given order per model."""
    metric_data, _ = da_results.rows_from_summary(
        SUMMARY, "DA-en", "run-1", ["recall", "specificity"]
    )
    assert metric_data[
        ["model_slug", "metric_slug", "metric_value"]
    ].values.tolist() == [
        ["model-a", "recall", 95.0],
        ["model-a", "specificity", 95.0],
        ["model-b", "recall", 70.0],
        ["model-b", "specificity", 80.0],
    ]


def test_excluded_models_are_left_out() -> None:
    """A model in EXCLUDED_MODELS is not written, even when in the summary."""
    excluded = "deepseek-v4.1-flash-1017"
    assert excluded in da_results.EXCLUDED_MODELS
    summary = pd.concat([SUMMARY, SUMMARY.head(1).assign(model=excluded)])
    metric_data, response_data = da_results.rows_from_summary(
        summary, "DA-en", "run-1", ["adjusted-balanced-accuracy"]
    )
    assert list(metric_data["model_slug"]) == ["model-a", "model-b"]
    assert list(response_data["model_slug"]) == ["model-a", "model-b"]


def test_response_data_has_only_the_known_counts(written) -> None:
    """n_items and n_call_errors are filled; tokens, retries and latency are empty."""
    response_data = pd.read_csv(written[2], keep_default_na=False, na_values=[""])
    assert list(response_data.columns) == results_files.RESPONSE_COLUMNS
    assert response_data[
        ["model_slug", "n_items", "n_call_errors"]
    ].values.tolist() == [
        ["model-a", 10, 0],
        ["model-b", 10, 1],
    ]
    assert response_data["output_tokens_total"].isna().all()


def test_metadata_lists_the_run_as_experiment(written) -> None:
    """The metadata holds DA-en's config entry and the run as its experiment."""
    metadata = json.loads(written[0].read_text())
    assert metadata["benchmark_slug"] == "DA-en"
    assert metadata["items_version"] == "v1"
    assert metadata["experiments"] == [{"experiment_slug": "run-1"}]
    assert [m["metric_slug"] for m in metadata["metrics"]] == [
        "adjusted-balanced-accuracy"
    ]
