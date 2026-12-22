r"""Build a fab-bench inputs file from built benchmark items.

Reads ``data/<language>/benchmark_items.jsonl`` (written by
``build_benchmark_items.py``) and writes ``data/<language>/inputs.jsonl`` next to it:
one rendered input per item, in the format ``fab-bench create-experiment`` expects.
Each line holds only ``benchmark_item_id`` and ``prompt``; the benchmark has no
``system_prompt`` today, so that key is left out rather than written as ``null``.

Run from the benchmark folder with (as an example):

    cd benchmarks/reading_comprehension_question_generation
    uv run python scripts/build_generation_inputs.py --language english
"""

import json
from pathlib import Path

import typer
from reading_comprehension_question_generation.items import load_items
from reading_comprehension_question_generation.prompts import (
    DEFAULT_PROMPT_NAME,
    UnsupportedGradeError,
    prompt_for_item,
)

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1] / "data"

ITEMS_FILENAME = "benchmark_items.jsonl"
INPUTS_FILENAME = "inputs.jsonl"


class InputsBuildError(ValueError):
    """Raised when inputs cannot be built; the message names the problem."""


def validate_language_folder(language: str) -> str:
    """Return ``language`` if it is safe to use as a single data-folder name."""
    if (
        not language.strip()
        or language in {".", ".."}
        or language != Path(language).name
        or "\\" in language
    ):
        raise InputsBuildError(
            f"Invalid --language '{language}': use a single folder name such as "
            "'english', without path separators."
        )
    return language


def build_inputs_for_language(
    language: str,
    data_root: Path,
    *,
    prompt_name: str,
    items_path: Path | None = None,
    output_path: Path | None = None,
) -> tuple[Path, int]:
    """Write ``data_root/<language>/inputs.jsonl`` from the language's built items.

    Returns the written path and the number of inputs. Every item becomes one input.
    """
    data_dir = data_root / validate_language_folder(language)
    resolved_items_path = items_path or (data_dir / ITEMS_FILENAME)
    try:
        items, _items_sha256 = load_items(resolved_items_path)
    except (OSError, ValueError) as exc:
        raise InputsBuildError(
            f"Could not load {resolved_items_path}; run build_benchmark_items.py "
            f"first: {exc}"
        ) from exc

    rows = []
    for item in items:
        try:
            prompt = prompt_for_item(prompt_name, item, language)
        except UnsupportedGradeError as exc:
            raise InputsBuildError(
                f"Item '{item['benchmark_item_id']}': {exc}"
            ) from exc
        if not prompt.strip():
            raise InputsBuildError(
                f"Rendered prompt for item '{item['benchmark_item_id']}' is blank"
            )
        rows.append({"benchmark_item_id": item["benchmark_item_id"], "prompt": prompt})

    resolved_output_path = output_path or (data_dir / INPUTS_FILENAME)
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
    return resolved_output_path, len(rows)


def build_generation_inputs(
    language: str = typer.Option(
        ...,
        "--language",
        "-l",
        help="Data folder name under the data root, for example 'english'.",
    ),
    data_root: Path = typer.Option(
        DEFAULT_DATA_ROOT,
        "--data-root",
        file_okay=False,
        help="Root data directory. Defaults to the package's data/ folder.",
    ),
    prompt_name: str = typer.Option(
        DEFAULT_PROMPT_NAME,
        "--prompt-name",
        help="Prompt template to render each item with (a key in prompts.yaml).",
    ),
    items_path: Path | None = typer.Option(
        None,
        "--items-path",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Built items file. Defaults to data/<language>/benchmark_items.jsonl.",
    ),
    output_path: Path | None = typer.Option(
        None,
        "--output-path",
        dir_okay=False,
        help=(
            "Where to write the inputs file. Defaults to data/<language>/inputs.jsonl."
        ),
    ),
) -> None:
    """Render every built item's prompt and write a fab-bench inputs file."""
    try:
        written_path, count = build_inputs_for_language(
            language,
            data_root,
            prompt_name=prompt_name,
            items_path=items_path,
            output_path=output_path,
        )
    except InputsBuildError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1) from exc

    typer.echo(f"Built {count} input(s) in {written_path}")
    typer.echo(f"Next: fab-bench check-inputs {written_path}")


def main() -> None:
    """Entry point."""
    typer.run(build_generation_inputs)


if __name__ == "__main__":
    main()
