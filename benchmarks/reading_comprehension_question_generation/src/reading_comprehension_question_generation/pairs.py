"""Turn a fab-bench experiment's raw responses into pairs and a status report."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from reading_comprehension_question_generation.items import load_items
from reading_comprehension_question_generation.parsing import parse_qa_pairs
from reading_comprehension_question_generation.prompts import (
    DEFAULT_PROMPT_NAME,
    PAIR_RANGES,
    UnsupportedGradeError,
    pair_range,
    prompt_for_item,
)

PAIRS_FILENAME = "pairs.jsonl"
RESPONSE_STATUS_FILENAME = "response_status.jsonl"
SUMMARY_FILENAME = "extraction_summary.json"

# Status of a response whose model call failed. Those rows have no output to parse.
CALL_ERROR = "call_error"
# Status of a response whose item is not in the items file, or whose item has a grade
# outside 1 to 4: there is no honest range to check against, so it is not parsed either.
NO_PAIR_RANGE = "no_pair_range"


class ExtractionError(ValueError):
    """Raised when an experiment cannot be read; the message names the problem."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, naming the file and line of any malformed line."""
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ExtractionError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return rows


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    """Write dict rows as JSONL, keeping non-ASCII text readable."""
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _row_order(row: dict[str, Any]) -> tuple[str, str]:
    """Sort key: model, then item id."""
    return str(row["model"]), str(row["benchmark_item_id"])


def _experiment_record(experiment_dir: Path) -> dict[str, Any]:
    """Return the fab-bench experiment's own ``experiment.json`` record.

    This replaces the old ``config.json``-based lookup: ``fab-bench`` writes its own
    ``experiment.json``, which gives ``inputs_sha256`` directly (there is no
    ``items_path``/``items_sha256`` recorded anywhere by ``fab-bench``, since it has no
    notion of a benchmark's items file).
    """
    record_path = experiment_dir / "experiment.json"
    if not record_path.is_file():
        raise ExtractionError(f"No experiment.json found in {experiment_dir}")
    try:
        return json.loads(record_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ExtractionError(f"Invalid JSON in {record_path}: {exc}") from exc


def _rendered_inputs_sha256(
    items: list[dict[str, Any]], prompt_name: str
) -> str | None:
    """The SHA-256 ``fab-bench`` would record for ``items``, rendered now.

    Matches ``fab_benchmark_runner``'s own stored form (canonical JSON per row,
    joined with newlines, then SHA-256'd) without importing that package, per the
    design's boundary: each row is rendered the same way
    ``scripts/build_generation_inputs.py`` renders it, as
    ``{benchmark_item_id, prompt, system_prompt: None}`` (rcqg sends no images), with
    sorted keys and unescaped Unicode. Returns ``None``, not an error, when an item's
    grade can no longer be rendered (for example after a grade was edited out of
    range): the mismatch itself is the signal, and this check only ever warns.
    """
    rows = []
    for item in items:
        try:
            prompt = prompt_for_item(prompt_name, item, item["language"])
        except UnsupportedGradeError:
            return None
        rows.append(
            {
                "benchmark_item_id": item["benchmark_item_id"],
                "prompt": prompt,
                "system_prompt": None,
            }
        )
    text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _items_hash_check(
    recorded_inputs_sha256: str | None, items: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare the items file's re-rendered inputs hash with the experiment's own.

    ``match`` is None when the check cannot be made (the experiment recorded no hash,
    or the current items no longer all render). It is a report only and never fails
    extraction.
    """
    current = _rendered_inputs_sha256(items, DEFAULT_PROMPT_NAME)
    return {
        "recorded_inputs_sha256": recorded_inputs_sha256,
        "current_inputs_sha256": current,
        "match": (
            (recorded_inputs_sha256 == current)
            if recorded_inputs_sha256 and current
            else None
        ),
    }


def _grades_by_item(
    items_path: Path | None,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Load the items file, returning the ``benchmark_item_id``-to-grade map and the
    items themselves (the items are also needed for the re-rendered-hash check).

    Response rows do not hold the grade, so each response's pair range comes from its
    item. There is no honest range without the file, so a missing or unreadable file
    is an error, not a default. ``fab-bench`` records no items path, so the caller
    must always supply one.
    """
    if items_path is None or not items_path.is_file():
        raise ExtractionError(
            "Cannot find the items file (needed for each text's grade and the "
            f"staleness check): {items_path or 'no --items-path given'}."
        )
    try:
        items, _ = load_items(items_path)
    except ValueError as exc:
        raise ExtractionError(f"Could not read items file {items_path}: {exc}") from exc
    return {item["benchmark_item_id"]: item["grade"] for item in items}, items


def _range_or_detail(
    item_id: object, grades: dict[str, int]
) -> tuple[tuple[int, int] | None, str | None]:
    """Return the response's (min, max) range, or ``(None, detail)`` why it has none."""
    if item_id not in grades:
        return None, f"item '{item_id}' is not in the items file"
    try:
        return pair_range(grades[item_id]), None
    except UnsupportedGradeError:
        return None, f"item '{item_id}' has grade {grades[item_id]} with no pair range"


def extract_run(experiment_dir: Path, items_path: Path | None = None) -> dict[str, Any]:
    """Extract pairs from every response in a fab-bench ``experiment_dir`` and write
    the three outputs.

    Reads ``experiment_dir/responses/*.jsonl`` and writes ``pairs.jsonl``,
    ``response_status.jsonl`` and ``extraction_summary.json`` into
    ``experiment_dir``, overwriting earlier copies. Parse problems are recorded, not
    raised. Each response is checked against the pair range for its item's grade,
    read from ``items_path`` (required: ``fab-bench`` records no items path of its
    own). A missing or unreadable items file raises ``ExtractionError`` before
    anything is written, because no response has a range without it. A response whose
    item is not in the file, or whose item has a grade outside 1 to 4, is instead a
    per-response ``no_pair_range`` outcome (like a failed call): it is not parsed, its
    range is null, and ``status_detail`` says why. Other responses in the experiment
    are extracted as usual. Returns the summary.
    """
    response_files = sorted((experiment_dir / "responses").glob("*.jsonl"))
    if not response_files:
        raise ExtractionError(
            f"No response files found in {experiment_dir / 'responses'}"
        )

    record = _experiment_record(experiment_dir)
    grades, items = _grades_by_item(items_path)

    rows = [row for f in response_files for row in _read_jsonl(f)]

    pair_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    for row in rows:
        item_id = row.get("benchmark_item_id")
        call_status = row.get("call_status")
        range_, detail = _range_or_detail(item_id, grades)
        min_pairs, max_pairs = range_ if range_ is not None else (None, None)
        if call_status == "error":
            # The call failed, so there is nothing to parse. The range is still filled
            # when the item has a supported grade.
            pairs, status, status_detail = [], CALL_ERROR, None
        elif detail is not None:
            # No honest range to check against, so this response is not parsed either.
            pairs, status, status_detail = [], NO_PAIR_RANGE, detail
        else:
            pairs, status = parse_qa_pairs(row.get("output"), min_pairs, max_pairs)
            status_detail = None
        base = {
            "experiment_id": row.get("experiment_id"),
            "model": row.get("model"),
            "benchmark_item_id": item_id,
            "text_id": item_id,  # the item id is the text_id (join key to texts)
        }
        status_rows.append(
            {
                **base,
                "call_status": call_status,
                "parse_status": status,
                "status_detail": status_detail,
                "min_pairs": min_pairs,
                "max_pairs": max_pairs,
                "extracted_pairs": len(pairs),
            }
        )
        pair_rows.extend(
            {
                **base,
                "pair_index": index,
                "question": pair.question,
                "answers": pair.answers,
                "parse_status": status,
                "min_pairs": min_pairs,
                "max_pairs": max_pairs,
                "extracted_pairs": len(pairs),
            }
            for index, pair in enumerate(pairs, start=1)
        )

    # A stable order, so reruns write identical files.
    status_rows.sort(key=_row_order)
    pair_rows.sort(key=lambda r: (*_row_order(r), r["pair_index"]))

    models: dict[str, dict[str, Any]] = {}
    for model in sorted({str(r["model"]) for r in status_rows}):
        model_rows = [r for r in status_rows if str(r["model"]) == model]
        models[model] = {
            "responses": len(model_rows),
            "total_pairs": sum(r["extracted_pairs"] for r in model_rows),
            "status_counts": dict(Counter(r["parse_status"] for r in model_rows)),
        }
    summary = {
        "experiment_id": record.get("experiment_id"),
        "pair_ranges": {
            str(grade): {"min_pairs": lo, "max_pairs": hi}
            for grade, (lo, hi) in PAIR_RANGES.items()
        },
        "items_file": _items_hash_check(record.get("inputs_sha256"), items),
        "models": models,
    }

    _write_jsonl(pair_rows, experiment_dir / PAIRS_FILENAME)
    _write_jsonl(status_rows, experiment_dir / RESPONSE_STATUS_FILENAME)
    (experiment_dir / SUMMARY_FILENAME).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary
