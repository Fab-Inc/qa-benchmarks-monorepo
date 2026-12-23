"""Command-line interface for the reading comprehension question generation (rcqg)."""

from pathlib import Path
from typing import Any

import typer
from phonics_benchmark.cmd import (
    EXPECTED_CLI_ERRORS,
    _echo_run_output,
    _execute_with_optional_sync,
    _load_local_run_config,
    _parse_cli_models,
    _timestamp_run_id,
    fetch_results_cmd,
    upload_results_cmd,
)
from phonics_benchmark.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MODEL_WORKERS,
    apply_execution_overrides,
    build_run_config,
)
from phonics_benchmark.llm import call_llm
from phonics_benchmark.runner import (
    _load_environment,
    _register_custom_models,
    download_default_custom_models,
    validate_registered_models,
)

from reading_comprehension_question_generation.items import load_items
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
from reading_comprehension_question_generation.prompts import (
    DEFAULT_PROMPT_NAME,
    prompt_for_item,
)

# The task name is set by the command, never by the config file (the shared harness
# rejects a "task" key in a config).
QUESTION_GENERATION_TASK = "question-generation"

# Where `scripts/build_benchmark_items.py` writes items. This is the benchmark folder's
# data/ directory; the run's --language is the data folder name (such as 'english'), so
# the default items file for a run is data/<language>/benchmark_items.jsonl.
DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
ITEMS_FILENAME = "benchmark_items.jsonl"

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


def run_generation_cmd(
    ctx: typer.Context,
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        exists=True,
        dir_okay=False,
        readable=True,
        help=(
            "Path to the JSON run config. Its items_path may be local or a gs:// "
            "URI. If omitted, use CLI options."
        ),
    ),
    run_id: str | None = typer.Option(
        None,
        "--run-id",
        help=(
            "Run identifier used as the output subdirectory. Defaults to 'default'. "
            "Alphanumeric and hyphens only."
        ),
    ),
    timestamped_output: bool = typer.Option(
        False,
        "--timestamped-output",
        help="Generate a UTC timestamp run ID for a non-overwriting run.",
    ),
    language: str | None = typer.Option(
        None,
        "--language",
        "-l",
        help=(
            "Data folder name for the run, for example 'english'. It is recorded in "
            "each result row and picks the default items file; each prompt's language "
            "comes from its item."
        ),
    ),
    models: str | None = typer.Option(
        None,
        "--models",
        help="Model list as comma-separated names or a JSON array string.",
    ),
    model: list[str] | None = typer.Option(
        None,
        "--model",
        "-m",
        help="Model name to evaluate. Repeatable compatibility option.",
    ),
    output_dir: Path = typer.Option(
        Path("results"),
        "--output-dir",
        help="Directory where run artifacts should be written.",
    ),
    items_path: Path | None = typer.Option(
        None,
        "--items-path",
        exists=True,
        dir_okay=False,
        readable=True,
        help=(
            "JSONL of benchmark items. Defaults to "
            "data/<language>/benchmark_items.jsonl in the benchmark folder."
        ),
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
        help="Do not refresh the shared repo-root custom_models.yaml before the run.",
    ),
    env_path: Path | None = typer.Option(
        None,
        "--env-path",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to a .env file with provider API keys.",
    ),
    prompt_name: str | None = typer.Option(
        None,
        "--prompt-name",
        help="Prompt template to render each item with (a key in prompts.yaml).",
    ),
    max_tokens: int | None = typer.Option(
        None,
        "--max-tokens",
        min=1,
        help="Maximum response tokens for each model call. Defaults to 10,000.",
    ),
    chunk_size: int = typer.Option(
        DEFAULT_CHUNK_SIZE,
        "--chunk-size",
        min=1,
        help="Number of pending items to evaluate before checkpointing results.",
    ),
    model_workers: int | None = typer.Option(
        None,
        "--model-workers",
        min=1,
        help=(
            "Maximum number of provider groups to run concurrently. "
            f"Defaults to the config value, or {DEFAULT_MODEL_WORKERS} without "
            "a config."
        ),
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Ignore existing results and rerun all model/item pairs.",
    ),
    retry_errors: bool = typer.Option(
        False,
        "--retry-errors",
        help="Retry only existing result rows with call_status=error.",
    ),
    results_dest: str | None = typer.Option(
        None,
        "--results-dest",
        help="GCS run prefix to mirror, for example gs://bucket/rcqg/runs/id/.",
    ),
) -> None:
    """Run the benchmark over the benchmark items with the chosen models."""

    try:
        if config is not None:
            run_config = _load_local_run_config(
                config,
                task=QUESTION_GENERATION_TASK,
                default_prompt_name=DEFAULT_PROMPT_NAME,
            )
            run_config = apply_execution_overrides(
                run_config,
                force=force,
                retry_errors=retry_errors,
                model_workers=model_workers,
                results_dest=results_dest,
            )
        else:
            effective_run_id = (
                _timestamp_run_id() if timestamped_output and run_id is None else run_id
            )
            model_names = _parse_cli_models(models, model)
            if items_path is None and language:
                # Resolved here because the shared config requires an items path.
                items_path = DEFAULT_DATA_ROOT / language / ITEMS_FILENAME
            run_config = build_run_config(
                run_id=effective_run_id,
                language=language,
                output_dir=output_dir,
                models=model_names,
                base_dir=Path.cwd(),
                task=QUESTION_GENERATION_TASK,
                items_path=items_path,
                prompt_name=prompt_name or DEFAULT_PROMPT_NAME,
                env_path=env_path,
                custom_models_path=custom_models_path,
                max_tokens=max_tokens,
                chunk_size=chunk_size,
                model_workers=(
                    model_workers
                    if model_workers is not None
                    else DEFAULT_MODEL_WORKERS
                ),
                force=force,
                retry_errors=retry_errors,
                results_dest=results_dest,
            )

        if not skip_models_download:
            download_default_custom_models()
        output = _execute_with_optional_sync(
            run_config,
            item_loader=load_items,
            prompt_builder=prompt_for_item,
        )
    except EXPECTED_CLI_ERRORS as e:
        typer.echo(f"ERROR: {e}", err=True)
        raise typer.Exit(1) from e

    _echo_run_output(output)
    if output["error_count"] > 0:
        raise typer.Exit(1)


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
    items_path: Path | None = typer.Option(
        None,
        "--items-path",
        exists=True,
        dir_okay=False,
        readable=True,
        help=(
            "Items file that gives each response's grade (and so its pair range) and "
            "is hash-checked against the run. Defaults to the path recorded in the "
            "run's config.json."
        ),
    ),
) -> None:
    """Extract Q&A pairs from a run's raw responses and report parse problems."""
    run_dir = _resolve_run_dir(run_id, output_dir, run_dir)

    try:
        summary = extract_run(run_dir, items_path)
    except (ExtractionError, OSError) as e:
        typer.echo(f"ERROR: {e}", err=True)
        raise typer.Exit(1) from e

    ranges = ", ".join(
        f"grade {grade}: {r['min_pairs']}-{r['max_pairs']}"
        for grade, r in summary["pair_ranges"].items()
    )
    typer.echo(f"Run: {summary['run_id']} (pairs per response by grade; {ranges})")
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
            "WARNING: the items file has changed since the run "
            "(its SHA-256 differs from the one in config.json)."
        )
    typer.echo(
        f"Wrote {PAIRS_FILENAME}, {RESPONSE_STATUS_FILENAME} and {SUMMARY_FILENAME} "
        f"in {run_dir}"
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
    function. Mirrors run-generation's setup: refresh the shared custom models file
    (unless skipped), load the .env, register custom models, then check the judge
    model is registered (``ConfigError`` if not).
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
    # Not checked by Typer, so a missing or unreadable file exits 1 like any other
    # unreadable input, through the items loader's error.
    items_path: Path | None = typer.Option(
        None,
        "--items-path",
        help=(
            "Items file with the passages. Defaults to the path recorded in the "
            "run's config.json."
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
    judge_sees: bool = typer.Option(
        False,
        "--judge-sees/--no-judge-sees",
        help=(
            "Narrow what each pair criterion sees to the slice declared in "
            "PAIR_VIEWS (passage / question / answers). The judge derives the "
            "correct answer from the passage instead of using the provided "
            "answer as ground truth. The active state is recorded in "
            "judge_summary.json's view_config."
        ),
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
            judge_sees=judge_sees,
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

    typer.echo(f"Run: {summary['run_id']}, judge model: {judge_model}")
    typer.echo(
        f"Judge calls: {result.calls_reused} reused, {result.calls_made} made, "
        f"{result.calls_failed} failed; {result.store.ignored} saved line(s) "
        "ignored (unreadable or another judge model)"
    )
    if not summary["items_file"]["passages_verified"]:
        typer.echo(
            "WARNING: passages not verified: the run's config.json records no "
            "items_sha256."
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


app.command("run-generation")(run_generation_cmd)
app.command("extract-pairs")(extract_pairs_cmd)
app.command("judge-pairs")(judge_pairs_cmd)

# The GCS sync commands are task-agnostic; reuse the phonics ones unchanged.
app.command("upload-results")(upload_results_cmd)
app.command("fetch-results")(fetch_results_cmd)


def main() -> None:
    """Main entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()  # pragma: no cover
