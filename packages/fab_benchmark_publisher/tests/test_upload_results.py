"""Tests for upload_results with a fake bucket (no network)."""

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest
from fab_benchmark_publisher import results_files, upload_results

CONFIG = {
    "schema_version": "1.0",
    "metrics": [
        {
            "metric_slug": "accuracy",
            "aggregation_type": "mean",
            "null_values_included": False,
        }
    ],
    "benchmarks": [
        {
            "benchmark_slug": b,
            "items_version": "v1",
            "n_items": 2,
            "subsets": [],
            "metrics": ["accuracy"],
        }
        for b in ("LK-en", "LK-sw")
    ],
}


class FakeBlob:
    """Stands in for a storage Blob: stores uploads in its FakeBucket."""

    def __init__(self, bucket, name):
        self.bucket, self.name = bucket, name

    def exists(self):
        return self.name in self.bucket.objects

    def upload_from_filename(self, path, content_type):
        self.bucket.objects[self.name] = (Path(path).read_text(), content_type)


class FakeBucket:
    """Stands in for a storage Bucket: {object name: (content, content type)}."""

    name = "fab-benchmarks-hub"

    def __init__(self):
        self.objects = {}

    def blob(self, name):
        return FakeBlob(self, name)


@pytest.fixture
def results(tmp_path):
    """CONFIG saved as config.json, and valid files for LK-en and LK-sw. Returns the
    folder holding both."""
    (tmp_path / "config.json").write_text(json.dumps(CONFIG))
    items = pd.DataFrame(
        {
            "experiment_slug": "exp-1",
            "model_slug": "model-a",
            "item_id": ["1", "2"],
            "call_failed": False,
            "value:accuracy": [100.0, 0.0],
        }
    )
    for b in ("LK-en", "LK-sw"):
        results_files.write_results_files(CONFIG, b, items, tmp_path / b)
    return tmp_path


def plan(tmp, date="2026-11-20"):
    """The planned uploads for the fixture's files on `date`."""
    return upload_results.planned_uploads(["LK-en", "LK-sw"], tmp, date)


def test_objects_go_to_a_dated_folder_per_benchmark(results):
    """Each benchmark gets benchmarks/<benchmark>/dt=<date>/, with its 3 files."""
    uploads = plan(results)
    assert [(name, content_type) for _, name, content_type in uploads[:3]] == [
        ("benchmarks/LK-en/dt=2026-11-20/LK-en_metadata.json", "application/json"),
        ("benchmarks/LK-en/dt=2026-11-20/LK-en_metric_data.csv", "text/csv"),
        ("benchmarks/LK-en/dt=2026-11-20/LK-en_response_data.csv", "text/csv"),
    ]
    assert len(uploads) == 6


def test_bucket_folder_sets_the_path_inside_the_bucket(results):
    """bucket_folder is stripped of '/' and may be nested or empty."""
    names = [
        n
        for _, n, _ in upload_results.planned_uploads(
            ["LK-en"], results, "2026-11-20", "/m/v2/"
        )
    ]
    assert names[0] == "m/v2/LK-en/dt=2026-11-20/LK-en_metadata.json"
    names = [
        n
        for _, n, _ in upload_results.planned_uploads(
            ["LK-en"], results, "2026-11-20", ""
        )
    ]
    assert names[0] == "LK-en/dt=2026-11-20/LK-en_metadata.json"


def test_second_upload_same_day_overwrites_with_a_warning(results, capsys):
    """Re-uploading the same day overwrites with a warning; another day is a new
    folder."""
    bucket = FakeBucket()
    assert upload_results.upload(plan(results), bucket) == []
    assert "WARNING" not in capsys.readouterr().out
    content, content_type = bucket.objects[
        "benchmarks/LK-sw/dt=2026-11-20/LK-sw_metric_data.csv"
    ]
    assert content.startswith("benchmark_slug,") and content_type == "text/csv"

    assert len(upload_results.upload(plan(results), bucket)) == 6
    assert "WARNING: overwriting gs://fab-benchmarks-hub/benchmarks/LK-en/" in (
        capsys.readouterr().out
    )
    assert upload_results.upload(plan(results, "2026-11-21"), bucket) == []
    assert len(bucket.objects) == 12


def run_dry(results, *extra):
    """main() with --dry-run on the fixture's config and files."""
    upload_results.main(
        [
            "--dry-run",
            "--config",
            str(results / "config.json"),
            "--results-dir",
            str(results),
            *extra,
        ]
    )


def test_dry_run_uploads_nothing(results, capsys):
    """--dry-run prints the plan for the selected benchmark only."""
    run_dry(results, "--benchmark", "LK-sw", "--date", "2026-11-20")
    out = capsys.readouterr().out
    assert "gs://fab-benchmarks-hub/benchmarks/LK-sw/dt=2026-11-20/" in out
    assert "LK-en" not in out
    assert "dry run: 3 files" in out


def test_an_error_stops_before_any_upload(results, capsys):
    """A missing or malformed file is reported, and the run stops with nothing
    planned or uploaded."""
    (results / "LK-sw" / "LK-sw_response_data.csv").unlink()
    with pytest.raises(SystemExit, match="Nothing uploaded"):
        run_dry(results)
    out = capsys.readouterr().out
    assert "ERROR: LK-sw: missing LK-sw_response_data.csv" in out
    assert "dry run" not in out


def test_a_warning_does_not_stop_the_upload(results, capsys):
    """Metadata out of date with the config is only a warning."""
    config = json.loads((results / "config.json").read_text())
    config["benchmarks"][0]["display_name_short"] = "LK English"
    (results / "config.json").write_text(json.dumps(config))
    run_dry(results)
    out = capsys.readouterr().out
    assert "WARNING: LK-en_metadata.json: differs from the results config" in out
    assert "dry run: 6 files" in out


def test_upload_goes_to_the_project_bucket(results, capsys, monkeypatch):
    """Without --dry-run, the files are uploaded through a storage client for the
    project, and a second run the same day reports the overwrites."""
    import google.cloud.storage

    bucket = FakeBucket()
    clients = []

    class FakeClient:
        def __init__(self, project):
            clients.append(project)

        def bucket(self, name):
            assert name == "fab-benchmarks-hub"
            return bucket

    monkeypatch.setattr(google.cloud.storage, "Client", FakeClient)
    monkeypatch.chdir(results)  # no .env to load here
    args = ["--config", "config.json", "--results-dir", ".", "--date", "2026-11-20"]
    upload_results.main(args)
    assert clients == ["fab-benchmarks-485014"]
    assert len(bucket.objects) == 6
    assert "uploaded 6 files to gs://fab-benchmarks-hub/benchmarks/" in (
        capsys.readouterr().out
    )
    upload_results.main(args)
    assert "WARNING: 6 files already existed and were overwritten" in (
        capsys.readouterr().out
    )


def test_unknown_benchmark_is_rejected(results, capsys):
    """--benchmark not in the results config is a usage error."""
    with pytest.raises(SystemExit):
        run_dry(results, "--benchmark", "DA-en")
    assert "--benchmark" in capsys.readouterr().err


def test_default_date_is_today_in_utc(results, capsys):
    """Without --date the folder is today's date in UTC."""
    run_dry(results)
    today_utc = dt.datetime.now(dt.UTC).date().isoformat()
    assert f"dt={today_utc}" in capsys.readouterr().out
