"""
TEMPORARY -- PENDING REVIEW BY THE DA (phonics benchmark) MAINTAINER.
Written outside the phonics team to get DA into the results schema; the points to
check are listed below.

IMPORTANT -- FIXED INPUT FILES. By default the script always reads the same files:
    gs://phonics-benchmark/phonics/outputs/phonics-relabelled-20261116/
        reports/english/model_summary_eligible.csv      (DA-en)
        reports/kiswahili/model_summary_eligible.csv    (DA-sw)
It does not look for the latest run. Before each use, make sure these are still the
files with the results to publish. If a newer run or report holds them, change
RUN_URI and SUMMARY_BY_BENCHMARK below, or pass --run-uri for a one-off run.
Otherwise the old results are written and uploaded again, with no error.
Reading these summaries from GCS is only how this first version works, not a
requirement. The DA maintainer can change the process completely: for example,
compute the per-model results in this script from the item-level outputs, or
produce them in any other way. All that matters is that the 3 files at the end
follow the results schema.

Write the DA-en and DA-sw result files in the results schema (results_schema.md
in fab-benchmarks-configs, branch tmp/results-schema, docs/)
from a phonics run's per-model summaries on GCS:

    gs://phonics-benchmark/phonics/outputs/<run>/reports/<language>/
        model_summary_eligible.csv

Output: <out-root> defaults to results/ at the repo root (not this benchmark's own
results/ folder, which holds the phonics runs). That folder is gitignored: the files
are never committed, and `python -m fab_benchmark_publisher.upload_results` checks
them and uploads them to GCS.

->  <out-root>/phonics/DA-en/
        DA-en_metadata.json
        DA-en_metric_data.csv
        DA-en_response_data.csv
    <out-root>/phonics/DA-sw/
        ... the same for Kiswahili

Run from the repo root (needs read access to the phonics-benchmark bucket):

    S=benchmarks/phonics_benchmark/scripts/write_results_files.py
    uv run python $S
    uv run python $S --benchmark DA-sw

Then check and upload (drop --dry-run to upload):

    uv run python -m fab_benchmark_publisher.upload_results --dry-run \\
        --config benchmarks/phonics_benchmark/results_config.json \\
        --results-dir results/phonics

The benchmarks and metrics are defined in the phonics folder's results_config.json.

Points for the DA maintainer to check:
  - Input: only per-model summaries are read, already aggregated by the phonics report
    (no item-level rows), so the values are copied, not recomputed. They are the
    eligible models only (coverage filter of the report); the schema leaves filtering
    to consumers, so model_summary_all_scored.csv may be the better input.
  - Metrics: only adjusted balanced accuracy for now, the leaderboard's number.
    METRIC_SOURCE also maps recall and specificity (rescaled from 0-1 to %), written
    if they are added to the config. CIs come from the report's bootstrap.
    Recall and specificity are pooled over words (ratio_of_sums).
    Is "non-decodable" the positive class, as the descriptions say?
    In the summaries, specificity = tn_count / (tn_count + fp_in_vocabulary):
    extra_predictions (flagged words not in the text?) are not counted. Intended?
  - Counts: n_items is expected_items; n_items_counted is n_scorable; n_items_null is
    the rest (call failed, parse failed or missing).
  - response_data: only n_items and n_call_errors are known; retries, tokens and
    latency are left empty (they may be in the run's item-level outputs).
  - experiment_slug is the run folder name, e.g. phonics-relabelled-20261116.
"""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from fab_benchmark_publisher.publisher import parse_gs_uri
from fab_benchmark_publisher.results_files import (
    load_results_config,
    write_aggregated_files,
)

# The run whose results are published. Fixed, not the latest run: update it (and
# SUMMARY_BY_BENCHMARK if the report paths change) whenever the results move.
RUN_URI = "gs://phonics-benchmark/phonics/outputs/phonics-relabelled-20261116"
# Google Cloud project the storage client bills to (as in upload_results).
PROJECT_ID = "fab-benchmarks-485014"
# Each benchmark's summary, relative to the run folder.
SUMMARY_BY_BENCHMARK = {
    "DA-en": "reports/english/model_summary_eligible.csv",
    "DA-sw": "reports/kiswahili/model_summary_eligible.csv",
}
# metric_slug -> (summary column, factor to the metric's unit). The CI columns are
# <column>_ci_low and <column>_ci_high.
METRIC_SOURCE = {
    "adjusted-balanced-accuracy": ("adjusted_balanced_accuracy", 1),
    # not in the config for now; ready if the DA maintainer adds them
    "recall": ("recall", 100),
    "specificity": ("specificity", 100),
}
# This benchmark's hand-written results config.
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "results_config.json"
# Default <out-root>: the repo's gitignored results/ folder, wherever the script is
# run from. <out-root>/<RESULTS_FOLDER>/<benchmark_slug>/ holds each benchmark's files.
OUT_ROOT = Path(__file__).resolve().parents[3] / "results"
RESULTS_FOLDER = "phonics"
# Never published, even when in the summary (set before the model is run).
EXCLUDED_MODELS = {"deepseek-v4.1-flash-1017"}


def rows_from_summary(
    summary: pd.DataFrame,
    benchmark_slug: str,
    experiment_slug: str,
    metric_slugs: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(metric_data, response_data) rows of one benchmark from its per-model summary:
    one row per model (overall only, EXCLUDED_MODELS left out), metrics in
    `metric_slugs` order."""
    summary = summary[~summary["model"].isin(EXCLUDED_MODELS)].sort_values("model")
    keys = pd.DataFrame(
        {
            "benchmark_slug": benchmark_slug,
            "experiment_slug": experiment_slug,
            "model_slug": summary["model"],
            "subset_key": "",
            "subset_value": "",
        }
    )
    metric_blocks = []
    for metric_slug in metric_slugs:
        column, factor = METRIC_SOURCE[metric_slug]
        metric_blocks.append(
            keys.assign(
                metric_slug=metric_slug,
                benchmark_metric_slug=f"{benchmark_slug}-{metric_slug}",
                metric_value=summary[column] * factor,
                metric_ci_low=summary[f"{column}_ci_low"] * factor,
                metric_ci_high=summary[f"{column}_ci_high"] * factor,
                n_items_counted=summary["n_scorable"],
                n_items_null=summary["expected_items"] - summary["n_scorable"],
            )
        )
    # the blocks are in config order, so a stable sort by model keeps it per model
    metric_data = pd.concat(metric_blocks).sort_values("model_slug", kind="stable")
    response_data = keys.assign(
        n_items=summary["expected_items"], n_call_errors=summary["call_failed"]
    )
    return metric_data, response_data


def main(argv: Sequence[str] | None = None) -> None:
    """Download each selected benchmark's summary and write its three files."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=list(SUMMARY_BY_BENCHMARK),
        help="only write this benchmark (repeatable; default: all)",
    )
    parser.add_argument("--run-uri", default=RUN_URI, help="the phonics run folder")
    parser.add_argument(
        "--project-id", default=PROJECT_ID, help="Google Cloud project ID"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = parser.parse_args(argv)

    from dotenv import load_dotenv
    from google.cloud import storage

    load_dotenv(".env")
    config = load_results_config(args.config)
    bucket_name, run_prefix = parse_gs_uri(args.run_uri.rstrip("/"))
    experiment_slug = run_prefix.rsplit("/", 1)[-1]
    bucket = storage.Client(project=args.project_id).bucket(bucket_name)
    with tempfile.TemporaryDirectory() as tmp:
        for benchmark in config["benchmarks"]:
            benchmark_slug = benchmark["benchmark_slug"]
            if args.benchmark and benchmark_slug not in args.benchmark:
                continue
            summary_path = Path(tmp) / f"{benchmark_slug}.csv"
            bucket.blob(
                f"{run_prefix}/{SUMMARY_BY_BENCHMARK[benchmark_slug]}"
            ).download_to_filename(summary_path)
            metric_data, response_data = rows_from_summary(
                pd.read_csv(summary_path),
                benchmark_slug,
                experiment_slug,
                benchmark["metrics"],
            )
            paths = write_aggregated_files(
                config,
                benchmark_slug,
                metric_data,
                response_data,
                args.out_root / RESULTS_FOLDER / benchmark_slug,
            )
            print(f"{benchmark_slug}: {len(response_data)} models from {args.run_uri}")
            for path in paths:
                print(f"  -> {path}")


if __name__ == "__main__":
    main()
