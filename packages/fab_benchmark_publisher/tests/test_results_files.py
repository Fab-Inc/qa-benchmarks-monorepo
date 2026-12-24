"""Tests for results_files: the shared writer of the results schema."""

import json
from pathlib import Path

import pandas as pd
import pytest
from fab_benchmark_publisher import results_files as rf


def metric(slug="accuracy", **overrides) -> dict:
    """A metric definition with only the fields the writer reads."""
    return {
        "metric_slug": slug,
        "aggregation_type": "mean",
        "null_values_included": False,
        **overrides,
    }


def benchmark(subsets=(), n_items=3, metrics=("accuracy",)) -> dict:
    """An EX-en benchmark entry."""
    return {
        "benchmark_slug": "EX-en",
        "items_version": "v1",
        "n_items": n_items,
        "subsets": list(subsets),
        "metrics": list(metrics),
    }


LEVEL = {
    "subset_key": "level",
    "display_name": "Level",
    "subsets_overlap": True,
    "values": [{"value": v, "display_name": v} for v in ("primary", "secondary")],
}


def items(**columns) -> pd.DataFrame:
    """Item rows of model-a on 3 items, with `columns` added."""
    return pd.DataFrame(
        {
            "experiment_slug": "exp-1",
            "model_slug": "model-a",
            "item_id": ["1", "2", "3"],
            "call_failed": [False, False, True],
            **columns,
        }
    )


def test_metric_row_leaves_nulls_out_or_fills_them() -> None:
    """Nulls are left out, or counted as the repo's null value when included."""
    rows = items(**{"value:accuracy": [100.0, 0.0, None]})

    assert rf.metric_row(metric(), rows) == {
        "metric_value": 50.0,
        "n_items_counted": 2,
        "n_items_null": 1,
    }
    included = metric(null_values_included=True)
    assert rf.metric_row(included, rows, null_value=0.0)["metric_value"] == 100 / 3


def test_metric_row_sum_and_ratio_of_sums() -> None:
    """sum adds the values; ratio_of_sums is sum(numerators) / sum(denominators)."""
    rows = items(
        **{
            "value:n": [1.0, 2.0, 3.0],
            "numerator:wer": [1.0, 3.0, 0.0],
            "denominator:wer": [10.0, 10.0, 20.0],
        }
    )
    assert rf.metric_row(metric("n", aggregation_type="sum"), rows)["metric_value"] == 6
    wer = metric("wer", aggregation_type="ratio_of_sums")
    assert rf.metric_row(wer, rows)["metric_value"] == 10.0


def test_metric_row_rejects_an_unknown_aggregation_type() -> None:
    """An aggregation_type the writer cannot compute is an error."""
    rows = items(**{"value:accuracy": [1.0, 0.0, 1.0]})
    with pytest.raises(ValueError, match="unknown aggregation_type median"):
        rf.metric_row(metric(aggregation_type="median"), rows)


def test_no_row_when_no_item_counts() -> None:
    """A block where every item is null gives no metric row."""
    assert rf.metric_row(metric(), items(**{"value:accuracy": [None] * 3})) is None


def test_response_row_tokens_over_items_with_a_value() -> None:
    """Totals and means are over the items with a value; answer = output - reasoning;
    a field no item has is empty."""
    row = rf.response_row(
        items(
            output_tokens=[10, 30, None],
            reasoning_tokens=[4, 6, None],
            latency_s=[1.0, 3.0, None],
            retry_count=[0, 2, 1],
        )
    )
    assert row["n_call_errors"] == 1
    assert (row["n_items_retried"], row["n_retries_total"]) == (2, 3)
    assert (row["output_tokens_total"], row["output_tokens_mean"]) == (40, 20)
    assert (row["reasoning_tokens_total"], row["reasoning_tokens_mean"]) == (10, 5)
    assert (row["answer_tokens_total"], row["answer_tokens_mean"]) == (30, 15)
    assert (row["input_tokens_total"], row["input_tokens_mean"]) == (None, None)
    assert (row["latency_s_total"], row["latency_s_median"]) == (4.0, 2.0)


def test_overlapping_subsets_give_a_block_per_value() -> None:
    """Overall first, then each value in config order; an item with two values
    counts in both."""
    data = items(**{"subset:level": ["primary", "primary|secondary", ""]})
    blocks = [(k, v, list(m)) for k, v, m in rf.subset_blocks(benchmark([LEVEL]), data)]
    assert blocks == [
        ("", "", [True, True, True]),
        ("level", "primary", [True, True, False]),
        ("level", "secondary", [False, True, False]),
    ]
    data = items(**{"subset:level": ["primary"] * 3})
    blocks = [(k, v) for k, v, _ in rf.subset_blocks(benchmark([LEVEL]), data)]
    assert blocks == [("", ""), ("level", "primary")]  # no item is secondary


def test_write_results_files(tmp_path) -> None:
    """The three files, with benchmark_slug first and benchmark_metric_slug."""
    config = {
        "schema_version": "1.0",
        "metrics": [metric(), metric("unused")],
        "benchmarks": [benchmark([LEVEL])],
    }
    data = items(
        **{
            "value:accuracy": [100.0, 0.0, None],
            "subset:level": ["primary", "primary|secondary", "secondary"],
        }
    )
    paths = rf.write_results_files(config, "EX-en", data, tmp_path)

    assert [p.name for p in paths] == [
        "EX-en_metadata.json",
        "EX-en_metric_data.csv",
        "EX-en_response_data.csv",
    ]
    metadata = json.loads(paths[0].read_text())
    assert [m["metric_slug"] for m in metadata["metrics"]] == ["accuracy"]
    assert metadata["experiments"] == [{"experiment_slug": "exp-1"}]
    assert metadata["subsets"] == [LEVEL]

    metric_data = pd.read_csv(paths[1], keep_default_na=False)
    assert list(metric_data.columns) == rf.METRIC_COLUMNS
    assert metric_data[
        ["benchmark_slug", "subset_value", "benchmark_metric_slug", "metric_value"]
    ].values.tolist() == [
        ["EX-en", "", "EX-en-accuracy", 50.0],
        ["EX-en", "primary", "EX-en-accuracy", 50.0],
        ["EX-en", "secondary", "EX-en-accuracy", 0.0],
    ]
    response_data = pd.read_csv(paths[2], keep_default_na=False)
    assert list(response_data.columns) == rf.RESPONSE_COLUMNS
    assert list(response_data["n_items"]) == [3, 2, 2]


def test_check_data_rejects_wrong_count_and_unknown_subset_value() -> None:
    """n_items must match per experiment; subset values must be in the config."""
    with pytest.raises(ValueError, match="3 items in the data, n_items is 4"):
        rf.check_data(benchmark(n_items=4), items())
    with pytest.raises(ValueError, match=r"\['tertiary'\]"):
        rf.check_data(benchmark([LEVEL]), items(**{"subset:level": ["tertiary"] * 3}))


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"metrics": [metric(), metric()], "benchmarks": []}, "duplicate slug"),
        ({"metrics": [metric("acc_v2")], "benchmarks": []}, "bad slugs"),
        ({"metrics": [], "benchmarks": [benchmark()]}, "undefined metrics"),
    ],
)
def test_load_results_config_rejects_bad_configs(tmp_path, config, message) -> None:
    """Duplicate or malformed slugs, and undefined metrics, are errors."""
    path = tmp_path / "results_config.json"
    path.write_text(json.dumps({"schema_version": "1.0", **config}))
    with pytest.raises(ValueError, match=message):
        rf.load_results_config(path)


CHECK_CONFIG = {
    "schema_version": "1.0",
    "metrics": [metric(value_range=[0, 100], ci_method=None)],
    "benchmarks": [benchmark([LEVEL])],
}


@pytest.fixture
def written(tmp_path) -> Path:
    """EX-en's valid files, written from CHECK_CONFIG; returns their folder."""
    data = items(
        **{
            "value:accuracy": [100.0, 0.0, 100.0],
            "subset:level": ["primary", "primary|secondary", "secondary"],
        }
    )
    rf.write_results_files(CHECK_CONFIG, "EX-en", data, tmp_path)
    return tmp_path


def edit_csv(path: Path, edit) -> None:
    """Rewrite a CSV after `edit(table)`, keeping empty cells empty."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    edit(table)
    table.to_csv(path, index=False)


def test_check_passes_files_from_the_writer(written) -> None:
    """Files written by write_results_files have no error and no warning."""
    assert rf.check_result_files(CHECK_CONFIG, "EX-en", written) == ([], [])


def test_check_reports_a_missing_file(written) -> None:
    """A missing file is an error, and nothing else is checked."""
    (written / "EX-en_response_data.csv").unlink()
    errors, _ = rf.check_result_files(CHECK_CONFIG, "EX-en", written)
    assert errors == [f"EX-en: missing EX-en_response_data.csv in {written}"]


def test_check_reports_bad_metadata(written) -> None:
    """Invalid JSON, missing keys and a wrong schema_version are errors."""
    path = written / "EX-en_metadata.json"
    path.write_text("{")
    assert (
        "not valid JSON" in rf.check_result_files(CHECK_CONFIG, "EX-en", written)[0][0]
    )
    path.write_text(json.dumps({"schema_version": "1.0"}))
    assert "missing keys" in rf.check_result_files(CHECK_CONFIG, "EX-en", written)[0][0]
    metadata = rf.benchmark_metadata(CHECK_CONFIG, "EX-en", ["exp-1"])
    path.write_text(json.dumps({**metadata, "schema_version": "0.9"}))
    errors, warnings = rf.check_result_files(CHECK_CONFIG, "EX-en", written)
    assert errors == ["EX-en_metadata.json: schema_version 0.9, expected 1.0"]
    assert "differs from the results config" in warnings[0]
    path.write_text(json.dumps({**metadata, "benchmark_slug": "EX-sw"}))
    errors, _ = rf.check_result_files(CHECK_CONFIG, "EX-en", written)
    assert errors == ["EX-en_metadata.json: benchmark_slug EX-sw"]


def test_check_reports_empty_metric_data(written) -> None:
    """metric_data with a header and no row is an error."""
    edit_csv(written / "EX-en_metric_data.csv", lambda t: t.drop(t.index, inplace=True))
    errors, _ = rf.check_result_files(CHECK_CONFIG, "EX-en", written)
    assert errors == ["EX-en_metric_data.csv: no rows"]


def test_check_passes_a_ci_that_holds_the_value(tmp_path) -> None:
    """With a ci_method, a CI around every value gives no warning."""
    config = {
        **CHECK_CONFIG,
        "metrics": [metric(value_range=[0, 100], ci_method="bootstrap")],
    }
    data = items(
        **{
            "value:accuracy": [100.0, 0.0, 100.0],
            "subset:level": ["primary", "primary|secondary", "secondary"],
        }
    )
    rf.write_results_files(config, "EX-en", data, tmp_path)

    def edit(table):
        table["metric_ci_low"] = "0"
        table["metric_ci_high"] = "100"

    edit_csv(tmp_path / "EX-en_metric_data.csv", edit)
    assert rf.check_result_files(config, "EX-en", tmp_path) == ([], [])


def test_check_reports_wrong_columns(written) -> None:
    """A renamed column is an error."""
    edit_csv(
        written / "EX-en_metric_data.csv",
        lambda t: t.rename(columns={"metric_value": "value"}, inplace=True),
    )
    errors, _ = rf.check_result_files(CHECK_CONFIG, "EX-en", written)
    assert errors[0].startswith("EX-en_metric_data.csv: columns")


@pytest.mark.parametrize(
    ("column", "value", "problem"),
    [
        ("benchmark_slug", "EX-sw", "benchmark_slug is not the file's"),
        ("experiment_slug", "exp-2", "experiment_slug not in the metadata"),
        ("subset_value", "tertiary", "subset_key/subset_value not in the metadata"),
        ("metric_slug", "f1", "metric_slug not in the metadata"),
        ("benchmark_metric_slug", "EX-en_accuracy", "is not <benchmark>-<metric>"),
        ("metric_value", "", "bad metric_value"),
        ("metric_value", "high", "bad metric_value"),
        ("n_items_counted", "1.5", "bad n_items_counted"),
        ("n_items_null", "two", "bad n_items_null"),
    ],
)
def test_check_reports_bad_metric_rows(written, column, value, problem) -> None:
    """Each kind of bad value in the last metric row is an error naming its row."""

    def set_last(table):
        table.loc[table.index[-1], column] = value

    edit_csv(written / "EX-en_metric_data.csv", set_last)
    errors, _ = rf.check_result_files(CHECK_CONFIG, "EX-en", written)
    assert any(problem in e and "(e.g. row 4)" in e for e in errors), errors


def test_check_reports_duplicate_rows(written) -> None:
    """Two response rows with the same key are an error."""
    path = written / "EX-en_response_data.csv"
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    pd.concat([table, table.tail(1)]).to_csv(path, index=False)
    errors, _ = rf.check_result_files(CHECK_CONFIG, "EX-en", written)
    assert errors == [
        "EX-en_response_data.csv: 2 rows with duplicate keys (e.g. row 4)"
    ]


def test_check_warns_on_minor_problems(written) -> None:
    """Out-of-range values, counts that do not add up and models missing from one
    file are warnings, not errors."""

    def edit(table):
        table.loc[0, "metric_value"] = "120"
        table.loc[0, "n_items_null"] = "5"
        table.loc[0, "model_slug"] = "model-b"

    edit_csv(written / "EX-en_metric_data.csv", edit)
    errors, warnings = rf.check_result_files(CHECK_CONFIG, "EX-en", written)
    assert errors == []
    assert any("1 accuracy values outside [0, 100]" in w for w in warnings)
    assert any(
        "n_items_counted + n_items_null is not n_items (3)" in w for w in warnings
    )
    assert any("only in metric_data ['model-b']" in w for w in warnings)


def test_check_warns_on_a_negative_count(written) -> None:
    """A negative token count (answer = output - reasoning, as the provider reported
    them) is a warning, not an error."""

    def edit(table):
        table.loc[0, "answer_tokens_total"] = "-5"

    edit_csv(written / "EX-en_response_data.csv", edit)
    errors, warnings = rf.check_result_files(CHECK_CONFIG, "EX-en", written)
    assert errors == []
    assert warnings == [
        "EX-en_response_data.csv: 1 rows with a negative answer_tokens_total "
        "(e.g. row 2)"
    ]


def test_check_warns_on_missing_or_wrong_ci(written) -> None:
    """With a ci_method in the metadata, a missing CI or one not holding the value
    is a warning."""
    config = {
        **CHECK_CONFIG,
        "metrics": [metric(value_range=[0, 100], ci_method="bootstrap")],
    }
    (written / "EX-en_metadata.json").write_text(
        json.dumps(rf.benchmark_metadata(config, "EX-en", ["exp-1"]))
    )

    def edit(table):
        table["metric_ci_low"] = "90"
        table["metric_ci_high"] = "95"
        table.loc[0, "metric_ci_high"] = ""

    edit_csv(written / "EX-en_metric_data.csv", edit)
    _, warnings = rf.check_result_files(config, "EX-en", written)
    assert any("1 accuracy rows without a CI" in w for w in warnings)
    assert any("accuracy values outside their CI" in w for w in warnings)


def test_check_warns_when_a_block_misses_a_metric(tmp_path) -> None:
    """A model block with fewer metrics than the others is a warning."""
    config = {
        "schema_version": "1.0",
        "metrics": [metric(), metric("f1")],
        "benchmarks": [benchmark(metrics=("accuracy", "f1"))],
    }
    data = items(**{"value:accuracy": [1.0, 0.0, 1.0], "value:f1": [None] * 3})
    rf.write_results_files(config, "EX-en", data, tmp_path)
    errors, warnings = rf.check_result_files(config, "EX-en", tmp_path)
    assert errors == []
    assert warnings == []  # one block, nothing to compare with
    data = pd.concat(
        [data, data.assign(model_slug="model-b", **{"value:f1": [1.0, 0.0, 1.0]})]
    )
    rf.write_results_files(config, "EX-en", data, tmp_path)
    _, warnings = rf.check_result_files(config, "EX-en", tmp_path)
    assert any("1 model blocks miss a metric" in w for w in warnings)


def test_the_lk_results_config_is_valid() -> None:
    """The repo's LK config loads, with items_version v1 for every benchmark."""
    lk_config = (
        Path(__file__).resolve().parents[3]
        / "benchmarks"
        / "linguistic_knowledge_benchmark"
        / "results_config.json"
    )
    config = rf.load_results_config(lk_config)
    assert {b["items_version"] for b in config["benchmarks"]} == {"v1"}
