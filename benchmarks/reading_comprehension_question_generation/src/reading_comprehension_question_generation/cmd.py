"""Command-line interface for the reading comprehension question generation (rcqg)."""

from pathlib import Path
from typing import Any

import typer
from phonics_benchmark.cmd import EXPECTED_CLI_ERRORS
from phonics_benchmark.llm import call_llm
from phonics_benchmark.runner import (
    _load_environment,
    _register_custom_models,
    download_default_custom_models,
    validate_registered_models,
)

from reading_comprehension_question_generation.fab_bench_subprocess import run_fab_bench
from reading_comprehension_question_generation.judging import (
    JUDGE_SUMMARY_FILENAME,
    PAIR_JUDGMENTS_FILENAME,
    SET_JUDGMENTS_FILENAME,
    STORE_FILENAME,
    JudgeLLM,
    JudgingError,
    judge_run,
    load_judging_inputs,
    write_judging_outputs,
)
from reading_comprehension_question_generation.pairs import (
    NO_PAIR_RANGE,
    PAIRS_FILENAME,
    RESPONSE_STATUS_FILENAME,
    SUMMARY_FILENAME,
    ExtractionError,
    extract_run,
)

# Fixed benchmark name for every fab-bench experiment this package creates, never a
# run-time option: fab-bench records it on the experiment and every response row.
BENCHMARK_NAME = "reading-comprehension-question-generation"

app = typer.Typer(
    name="reading-comprehension-question-generation",
    help=(
        "Run the reading comprehension question generation benchmark from a config "
        "file or CLI options."
    ),
)


@app.callback(invoke_without_command=True)
def setup(ctx: typer.Context) -> None:
    """Reading comprehension question generation benchmark."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()


def create_experiment_cmd(
    inputs: str = typer.Option(
        ...,
        "--inputs",
        help=(
            "Inputs file written by scripts/build_generation_inputs.py: a local "
            "path or a gs:// URI."
        ),
    ),
    dest: str = typer.Option(
        ..., "--dest", help="Experiment folder: a local path or a gs:// URI."
    ),
    max_tokens: str = typer.Option(
        ...,
        "--max-tokens",
        help="Response token limit for every call, or 'none' for no limit.",
    ),
    experiment_id: str | None = typer.Option(
        None,
        "--experiment-id",
        help="The experiment's name. Defaults to a short hash of its contents.",
    ),
    copy_images: bool = typer.Option(
        False,
        "--copy-images",
        help="Copy images into the experiment folder instead of referencing them.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Check everything and show a few inputs, without writing anything.",
    ),
) -> None:
    """Store a built inputs file as a fab-bench experiment any model can run on."""
    args = [
        "create-experiment",
        "--inputs",
        inputs,
        "--dest",
        dest,
        "--benchmark",
        BENCHMARK_NAME,
        "--max-tokens",
        max_tokens,
    ]
    if experiment_id is not None:
        args += ["--experiment-id", experiment_id]
    if copy_images:
        args.append("--copy-images")
    if dry_run:
        args.append("--dry-run")
    exit_code = run_fab_bench(args)
    if exit_code != 0:
        raise typer.Exit(exit_code)


def run_experiment_cmd(
    config: str = typer.Option(
        ..., "--config", "-c", help="Run config: a local JSON file or a gs:// URI."
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Ignore existing results and rerun all calls."
    ),
    retry_errors: bool = typer.Option(
        False,
        "--retry-errors",
        help="Also rerun the calls that failed, besides those not made yet.",
    ),
    model_workers: int | None = typer.Option(
        None, "--model-workers", min=1, help="How many models to run at once."
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Report the calls a run would make or reuse, without running them.",
    ),
) -> None:
    """Run a config's models over its fab-bench experiment, local or on GCS."""
    args = ["run", "--config", config]
    if force:
        args.append("--force")
    if retry_errors:
        args.append("--retry-errors")
    if model_workers is not None:
        args += ["--model-workers", str(model_workers)]
    if dry_run:
        args.append("--dry-run")
    exit_code = run_fab_bench(args)
    if exit_code != 0:
        raise typer.Exit(exit_code)


def upload_results_cmd(
    source: Path = typer.Option(
        ...,
        "--source",
        exists=True,
        file_okay=False,
        readable=True,
        help="Local fab-bench experiment folder to upload.",
    ),
    dest: str = typer.Option(..., "--dest", help="Destination gs:// URI."),
) -> None:
    """Copy a local fab-bench experiment, and its results, to GCS."""
    exit_code = run_fab_bench(["upload-experiment", str(source), dest])
    if exit_code != 0:
        raise typer.Exit(exit_code)


def fetch_results_cmd(
    experiment: str = typer.Option(
        ..., "--experiment", help="The experiment's gs:// URI."
    ),
    dest: Path = typer.Option(
        ..., "--dest", file_okay=False, help="Local folder to download into."
    ),
    model: str | None = typer.Option(
        None, "--model", help="Download only this model's results and record."
    ),
) -> None:
    """Download a fab-bench experiment's inputs, records and results, without images."""
    args = ["fetch-results", "--experiment", experiment, "--dest", str(dest)]
    if model is not None:
        args += ["--model", model]
    exit_code = run_fab_bench(args)
    if exit_code != 0:
        raise typer.Exit(exit_code)


def _resolve_run_dir(
    run_id: str | None, output_dir: Path, run_dir: Path | None
) -> Path:
    """The run folder: --run-dir, else --output-dir/--run-id; exit 1 with neither."""
    if run_dir is not None:
        return run_dir
    if run_id is None:
        typer.echo("ERROR: give --run-dir, or --run-id with --output-dir.", err=True)
        raise typer.Exit(1)
    return output_dir / run_id


def extract_pairs_cmd(
    experiment_dir: Path = typer.Option(
        ...,
        "--experiment-dir",
        exists=True,
        file_okay=False,
        readable=True,
        help="Path to the fab-bench experiment folder.",
    ),
    items_path: Path = typer.Option(
        ...,
        "--items-path",
        exists=True,
        dir_okay=False,
        readable=True,
        help=(
            "Items file that gives each response's grade (and so its pair range) "
            "and is hash-checked against the experiment's inputs. Required: "
            "fab-bench records no items path of its own."
        ),
    ),
) -> None:
    """Extract Q&A pairs from an experiment's responses and report parse problems."""
    try:
        summary = extract_run(experiment_dir, items_path)
    except (ExtractionError, OSError) as e:
        typer.echo(f"ERROR: {e}", err=True)
        raise typer.Exit(1) from e

    ranges = ", ".join(
        f"grade {grade}: {r['min_pairs']}-{r['max_pairs']}"
        for grade, r in summary["pair_ranges"].items()
    )
    typer.echo(
        f"Experiment: {summary['experiment_id']} "
        f"(pairs per response by grade; {ranges})"
    )
    for model, counts in summary["models"].items():
        statuses = ", ".join(
            f"{k}={v}" for k, v in sorted(counts["status_counts"].items())
        )
        typer.echo(
            f"  {model}: {counts['responses']} response(s), "
            f"{counts['total_pairs']} pair(s); {statuses}"
        )
    no_pair_range_total = sum(
        counts["status_counts"].get(NO_PAIR_RANGE, 0)
        for counts in summary["models"].values()
    )
    if no_pair_range_total:
        typer.echo(
            f"{no_pair_range_total} response(s) have no pair range (item not in the "
            f"items file, or an unsupported grade); see status_detail in "
            f"{RESPONSE_STATUS_FILENAME}."
        )
    match = summary["items_file"]["match"]
    if match is False:
        typer.echo(
            "WARNING: the items file has changed since the experiment was created "
            "(its re-rendered inputs hash differs from the experiment's recorded "
            "inputs_sha256)."
        )
    typer.echo(
        f"Wrote {PAIRS_FILENAME}, {RESPONSE_STATUS_FILENAME} and {SUMMARY_FILENAME} "
        f"in {experiment_dir}"
    )


def build_judge_llm(
    judge_model: str,
    *,
    env_path: Path | None,
    custom_models_path: Path | None,
    skip_models_download: bool,
) -> JudgeLLM:
    """Set up fdllm for ``judge_model`` and return the judge ``llm`` adapter.

    The only place the judging step touches fdllm, so tests replace this one
    function: refresh the shared custom models file (unless skipped), load the
    .env, register custom models, then check the judge model is registered
    (``ConfigError`` if not).
    """
    if not skip_models_download:
        download_default_custom_models()
    _load_environment(env_path)
    _register_custom_models(custom_models_path)
    validate_registered_models([judge_model])

    def llm(
        prompt: str,
        *,
        model: str,
        max_tokens: int,
        response_schema: type,
        system_prompt: str | None = None,
    ) -> dict:
        # Judge calls are recorded in judge_calls.jsonl, so phonics logging is off.
        return call_llm(
            prompt,
            model,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            should_log=False,
            response_schema=response_schema,
        )

    return llm


def _format_mean(mean: float | None, count: int) -> str:
    return "n/a" if mean is None else f"{mean:.1f} (n={count})"


def _format_item_counts(counts: dict[str, Any]) -> str:
    """Benchmark score, then the benchmark items it covers and those left out."""
    unscored = counts["benchmark_items_unscored_by_reason"]
    reasons = ", ".join(f"{k}={v}" for k, v in unscored.items())
    score = counts["benchmark_score"]
    return (
        f"benchmark score {'n/a' if score is None else f'{score:.1f}'} over "
        f"{counts['benchmark_items_scored']} benchmark item(s) scored, "
        f"{sum(unscored.values())} unscored" + (f" ({reasons})" if reasons else "")
    )


def judge_pairs_cmd(
    run_id: str | None = typer.Option(
        None,
        "--run-id",
        help="Run identifier: the run folder under --output-dir.",
    ),
    output_dir: Path = typer.Option(
        Path("results"),
        "--output-dir",
        help="Directory that holds the run folder (used with --run-id).",
    ),
    run_dir: Path | None = typer.Option(
        None,
        "--run-dir",
        exists=True,
        file_okay=False,
        help="Path to the run folder itself, instead of --run-id and --output-dir.",
    ),
    judge_model: str = typer.Option(
        ...,
        "--judge-model",
        help="FDLLM model name of the judge. Each judge model gets its own folder.",
    ),
    items_path: Path = typer.Option(
        ...,
        "--items-path",
        exists=True,
        dir_okay=False,
        readable=True,
        help=(
            "Items file with the passages, and is hash-checked against the "
            "experiment's inputs. Required: fab-bench records no items path of "
            "its own."
        ),
    ),
    pair_rubric_path: Path | None = typer.Option(
        None,
        "--pair-rubric-path",
        exists=True,
        dir_okay=False,
        readable=True,
        help=(
            "Pair rubric YAML. Defaults to the committed reading_comp_pair_rubric.yaml."
        ),
    ),
    set_rubric_path: Path | None = typer.Option(
        None,
        "--set-rubric-path",
        exists=True,
        dir_okay=False,
        readable=True,
        help=(
            "Set rubric YAML. Defaults to the committed reading_comp_set_rubric.yaml."
        ),
    ),
    env_path: Path | None = typer.Option(
        None,
        "--env-path",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to a .env file with provider API keys.",
    ),
    custom_models_path: Path | None = typer.Option(
        None,
        "--custom-models-path",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to the FDLLM custom models YAML file.",
    ),
    skip_models_download: bool = typer.Option(
        False,
        "--skip-models-download",
        help="Do not refresh the shared repo-root custom_models.yaml before judging.",
    ),
    workers: int = typer.Option(
        4,
        "--workers",
        min=1,
        help="Number of judgments in flight at once.",
    ),
) -> None:
    """Judge a run's extracted pairs with the pair and set rubrics."""
    run_dir = _resolve_run_dir(run_id, output_dir, run_dir)

    try:
        # Inputs and the items hash first, so a bad run stops before model setup.
        inputs = load_judging_inputs(
            run_dir,
            items_path,
            pair_rubric_path=pair_rubric_path,
            set_rubric_path=set_rubric_path,
        )
        llm = build_judge_llm(
            judge_model,
            env_path=env_path,
            custom_models_path=custom_models_path,
            skip_models_download=skip_models_download,
        )
        result = judge_run(
            run_dir, inputs, judge_model=judge_model, llm=llm, workers=workers
        )
        summary = write_judging_outputs(result, inputs)
    # JudgingError subclasses ValueError (so EXPECTED_CLI_ERRORS catches it today);
    # list it so the catch does not depend on that.
    except (*EXPECTED_CLI_ERRORS, JudgingError, OSError) as e:
        typer.echo(f"ERROR: {e}", err=True)
        raise typer.Exit(1) from e

    typer.echo(f"Run: {summary['experiment_id']}, judge model: {judge_model}")
    typer.echo(
        f"Judge calls: {result.calls_reused} reused, {result.calls_made} made, "
        f"{result.calls_failed} failed; {result.store.ignored} saved line(s) "
        "ignored (unreadable or another judge model)"
    )
    if not summary["items_file"]["passages_verified"]:
        typer.echo(
            "WARNING: passages not verified: the experiment's experiment.json "
            "records no inputs_sha256."
        )
    if summary["passage_missing"]:
        typer.echo(
            "WARNING: no passage in the items file for "
            + ", ".join(summary["passage_missing"])
            + "; their pairs were not judged."
        )
    for model, counts in summary["models"].items():
        not_judged = ", ".join(
            f"{k}={v}" for k, v in counts["not_judged_by_status"].items()
        )
        typer.echo(
            f"  {model}: {counts['pairs_judged']} pair(s) judged "
            f"({counts['pair_judgments_with_failed_sections']} with failed "
            f"sections), mean pair score "
            f"{_format_mean(counts['mean_pair_score'], counts['pairs_scored'])}; "
            f"{counts['sets_judged']} set(s) judged "
            f"({counts['set_judgments_with_failed_sections']} with failed "
            f"sections), mean set score "
            f"{_format_mean(counts['mean_set_score'], counts['sets_scored'])}; "
            f"{_format_item_counts(counts)}"
            + (f"; not judged: {not_judged}" if not_judged else "")
        )
    typer.echo(
        f"Wrote {PAIR_JUDGMENTS_FILENAME}, {SET_JUDGMENTS_FILENAME}, "
        f"{STORE_FILENAME} and {JUDGE_SUMMARY_FILENAME} in {result.out_dir}"
    )


app.command("create-experiment")(create_experiment_cmd)
app.command("run-experiment")(run_experiment_cmd)
app.command("extract-pairs")(extract_pairs_cmd)
app.command("judge-pairs")(judge_pairs_cmd)

# These wrap fab-bench's own GCS sync (fab-bench upload-experiment/fetch-results), not
# phonics_benchmark's; phonics_benchmark's and decodable_text_generation's own
# upload-results/fetch-results commands are unchanged.
app.command("upload-results")(upload_results_cmd)
app.command("fetch-results")(fetch_results_cmd)


def main() -> None:
    """Main entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()  # pragma: no cover
