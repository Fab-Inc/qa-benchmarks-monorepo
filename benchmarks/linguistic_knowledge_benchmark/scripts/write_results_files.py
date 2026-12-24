#!/usr/bin/env python3
"""
Write this benchmark's result files, in the results schema (results_schema.md in
fab-benchmarks-configs, branch tmp/results-schema, docs/), one set per language.

Output: <out-root> defaults to results/ at the repo root (not this benchmark's own
results/ folder). That folder is gitignored: the files are never committed, and
`python -m fab_benchmark_publisher.upload_results` checks them and uploads them to GCS.

    <out-root>/linguistic-knowledge/LK-en/
        LK-en_metadata.json        the benchmark's entry in results_config.json, its
                                   metrics' definitions, the experiments in the data
        LK-en_metric_data.csv      one row per (experiment, model, subset, metric)
        LK-en_response_data.csv    one row per (experiment, model, subset): call
                                   errors, retries, tokens, latency
    <out-root>/linguistic-knowledge/LK-sw/
        ... the same for Kiswahili

Run from the repo root:

    # both languages, from their default judged folders (BENCHMARKS below)
    uv run python benchmarks/linguistic_knowledge_benchmark/scripts/write_results_files.py

    # just one, from another judged folder
    uv run python benchmarks/linguistic_knowledge_benchmark/scripts/write_results_files.py \
        --benchmark LK-en --judged-dir LK-en <experiment folder>/<judging pass folder>

Inputs, per language:
  - results_config.json, next to this benchmark's scripts/ folder (RESULTS_CONFIG):
    the benchmark's entry, its subsets and its metrics' definitions.
  - the judged folder: one <JUDGED_FILE_PREFIX><model>.csv per model, in
    <experiment folder>/<judging pass folder> (shared_utils.experiment_dir). Only
    models active in the model list (MODELS_LIST_YAML in shared_utils.py) are
    published: a model dropped from that list can still have files in the cache.
    Models in EXCLUDED_MODELS are never published, even when listed and judged.
    experiment_slug is the name of the experiment folder holding the judged folder.

Accuracy of each item (see item_rows):
  scored       has a verdict (the fallback judge's where it gave one, else
               is_correct): 100 if correct, 0 if wrong
  bad format   the model was called fine but its answer got no verdict (empty, or
               unreadable even to the fallback judge): null
  call error   call_status == "error": the provider failed, the model never
               answered: null
Nulls are left out of the accuracy: they are not in the mean or its denominator
(null_values_included is false in the config).

Tokens are used as recorded in the cache: input = total_tokens - completion_tokens,
output = completion_tokens, reasoning = reasoning_tokens. They are only right once
fabdata-llm reports them the same way for every provider, which they are not yet in
the cache:
  - Gemini: completion_tokens leaves out thinking tokens, so input is over-counted
    and answer (output - reasoning) is negative. fabdata-llm PR 55 fixes new calls;
    cached rows need completion += reasoning.
  - Grok: the same (completion_tokens is the answer only). Not covered by PR 55.
  - Claude: reasoning_tokens is 25 on every row, not a real count.
Follow-up: merge PR 55, record input tokens (TokensUsedInput) in run_bench.py,
migrate the cached Gemini and Grok rows, fix Grok and Claude reasoning in fdllm.

This script is standalone on purpose: nothing imports it, so deleting it (and its
test, tests/test_write_results_files.py) removes it cleanly.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd
from fab_benchmark_publisher.results_files import (
    load_results_config,
    write_results_files,
)
from linguistic_knowledge_benchmark.run_bench import CALL_STATUS_ERROR
from linguistic_knowledge_benchmark.shared_utils import (
    EVAL_MODELS,
    MODELS_LIST_YAML,
    REPO_ROOT,
    experiment_dir,
)

# This benchmark's hand-written results config.
RESULTS_CONFIG = Path(__file__).resolve().parents[1] / "results_config.json"
# <out-root>/<RESULTS_FOLDER>/<benchmark_slug>/ holds each language's files.
RESULTS_FOLDER = "linguistic-knowledge"
# Never published, even when listed in the model list and judged (set before the
# model is run).
EXCLUDED_MODELS = {"deepseek-v4.1-flash-1017"}

# The names judge_bench.py writes judged responses under, inside an experiment folder:
# one folder per judging pass, one <JUDGED_FILE_PREFIX><model>.csv per model.
JUDGED_FALLBACK_DIR_NAME = "responses_judged_fallback"
JUDGED_FILE_PREFIX = "responses_judged_"

# One row per language: the exact judged folder to publish is
# experiment_dir(language, experiment) / judged_pass. JUDGED_FALLBACK_DIR_NAME is the
# pass the leaderboard publishes today. Override the folder per run with --judged-dir.
BENCHMARKS: list[dict] = [
    {
        "benchmark_slug": "LK-en",
        "language": "english",
        "experiment": "final-137-items",
        "judged_pass": JUDGED_FALLBACK_DIR_NAME,
    },
    {
        "benchmark_slug": "LK-sw",
        "language": "kiswahili",
        "experiment": "final-135-items",
        "judged_pass": JUDGED_FALLBACK_DIR_NAME,
    },
]


def item_rows(
    judged: pd.DataFrame, model_slug: str, experiment_slug: str, subset_keys: list[str]
) -> pd.DataFrame:
    """Turn one model's judged CSV into the item rows of the results schema.

    Accuracy and tokens follow the module docstring; each subset key is a column of
    the judged file (e.g. domain), copied as the item's subset value.
    """
    verdict = judged["is_correct"]
    if "is_correct_fallback" in judged.columns:
        verdict = judged["is_correct_fallback"].fillna(verdict)
    call_failed = judged["call_status"].astype(str).eq(CALL_STATUS_ERROR)
    is_correct = verdict.astype(str).str.lower().eq("true")
    accuracy = (is_correct * 100.0).where(verdict.notna() & ~call_failed)
    rows = pd.DataFrame(
        {
            "experiment_slug": experiment_slug,
            "model_slug": model_slug,
            "item_id": judged["question_id"].astype(str),
            "call_failed": call_failed,
            "value:accuracy": accuracy,
            "retry_count": judged["retry_count"],
            "input_tokens": judged["total_tokens"] - judged["completion_tokens"],
            "output_tokens": judged["completion_tokens"],
            "reasoning_tokens": judged["reasoning_tokens"],
            "latency_s": judged["latency"],
        }
    )
    for key in subset_keys:
        rows[f"subset:{key}"] = judged[key].astype(str)
    return rows


def load_items(
    judged_dir: Path, listed_models: Iterable[str], subset_keys: list[str]
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Item rows of every listed model judged in one folder.

    Only models in `listed_models` and not in EXCLUDED_MODELS are published; the two
    mismatches are returned so the run can report them instead of failing.

    Returns:
        (item rows, listed models with no judged file, judged models not listed).
    """
    judged_file_by_model = {
        path.stem.removeprefix(JUDGED_FILE_PREFIX): path
        for path in judged_dir.glob(f"{JUDGED_FILE_PREFIX}*.csv")
    }
    for model in EXCLUDED_MODELS:
        judged_file_by_model.pop(model, None)
    listed_models = [m for m in listed_models if m not in EXCLUDED_MODELS]
    # a judged folder sits directly in its experiment folder
    experiment_slug = judged_dir.parent.name
    parts = [
        item_rows(
            pd.read_csv(judged_file_by_model[model]),
            model,
            experiment_slug,
            subset_keys,
        )
        for model in listed_models
        if model in judged_file_by_model
    ]
    listed_not_judged = [m for m in listed_models if m not in judged_file_by_model]
    judged_not_listed = sorted(set(judged_file_by_model) - set(listed_models))
    items = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return items, listed_not_judged, judged_not_listed


def write_benchmark(
    benchmark_slug: str,
    judged_dir: Path,
    *,
    listed_models: Iterable[str],
    config_path: Path,
    out_root: Path,
) -> None:
    """Write the three result files of one benchmark and print what was published.

    Stops the run (SystemExit) when no listed model has a judged file, e.g. a wrong
    or missing judged folder.
    """
    config = load_results_config(config_path)
    benchmark = next(
        b for b in config["benchmarks"] if b["benchmark_slug"] == benchmark_slug
    )
    subset_keys = [subset["subset_key"] for subset in benchmark["subsets"]]
    items, listed_not_judged, judged_not_listed = load_items(
        judged_dir, listed_models, subset_keys
    )
    if items.empty:
        raise SystemExit(f"ERROR: {benchmark_slug}: no judged model in {judged_dir}")
    paths = write_results_files(
        config,
        benchmark_slug,
        items,
        out_root / RESULTS_FOLDER / benchmark_slug,
    )

    print(f"{benchmark_slug}: {items['model_slug'].nunique()} models from {judged_dir}")
    model_list_name = MODELS_LIST_YAML.name
    if listed_not_judged:
        print(
            f"  in {model_list_name} but not judged here: "
            + ", ".join(listed_not_judged)
        )
    if judged_not_listed:
        print(
            f"  judged but not in {model_list_name} (left out): "
            + ", ".join(judged_not_listed)
        )
    for path in paths:
        print(f"  -> {path}")


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and write the result files of each selected benchmark.

    `argv` defaults to the real command line; tests pass their own.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=[b["benchmark_slug"] for b in BENCHMARKS],
        help="only write this benchmark (repeatable; default: all)",
    )
    parser.add_argument(
        "--judged-dir",
        action="append",
        nargs=2,
        metavar=("BENCHMARK", "FOLDER"),
        default=[],
        help="judged responses folder to read for one benchmark, instead of its "
        "default in BENCHMARKS (repeatable)",
    )
    parser.add_argument("--config", type=Path, default=RESULTS_CONFIG)
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args(argv)
    judged_dir_overrides = {slug: Path(folder) for slug, folder in args.judged_dir}
    unknown_slugs = set(judged_dir_overrides) - {
        b["benchmark_slug"] for b in BENCHMARKS
    }
    if unknown_slugs:
        parser.error(f"--judged-dir: unknown benchmark(s) {', '.join(unknown_slugs)}")

    for benchmark in BENCHMARKS:
        benchmark_slug = benchmark["benchmark_slug"]
        if args.benchmark and benchmark_slug not in args.benchmark:
            continue
        default_judged_dir = (
            experiment_dir(benchmark["language"], benchmark["experiment"])
            / benchmark["judged_pass"]
        )
        write_benchmark(
            benchmark_slug,
            judged_dir_overrides.get(benchmark_slug, default_judged_dir),
            listed_models=EVAL_MODELS,
            config_path=args.config,
            out_root=args.out_root,
        )


if __name__ == "__main__":
    main()
