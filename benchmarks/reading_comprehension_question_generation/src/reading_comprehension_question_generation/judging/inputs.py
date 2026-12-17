"""Read and validate a run's judging inputs: run files, items file and rubrics."""

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from phonics_benchmark.config import ConfigError
from rubric_judge import Section, load_rubric, rubric_sha256

from reading_comprehension_question_generation.items import load_items
from reading_comprehension_question_generation.judging.errors import JudgingError
from reading_comprehension_question_generation.pairs import (
    PAIRS_FILENAME,
    RESPONSE_STATUS_FILENAME,
)
from reading_comprehension_question_generation.utils import read_jsonl

# inputs.py lives at src/<pkg>/judging/ ; the benchmark root is three levels up.
_RUBRIC_DIR = Path(__file__).resolve().parents[3] / "rubrics" / "v0.3"
PAIR_RUBRIC_PATH = _RUBRIC_DIR / "reading_comp_pair_rubric.yaml"
SET_RUBRIC_PATH = _RUBRIC_DIR / "reading_comp_set_rubric.yaml"
GRADE_TARGETS_PATH = _RUBRIC_DIR / "reading_comp_grade_targets.yaml"

PAIR_REQUIRED_FIELDS = (
    "run_id",
    "model",
    "benchmark_item_id",
    "text_id",
    "pair_index",
    "question",
    "answers",
    "parse_status",
)
STATUS_REQUIRED_FIELDS = (
    "run_id",
    "model",
    "benchmark_item_id",
    "parse_status",
    "min_pairs",
    "max_pairs",
    "extracted_pairs",
)


@dataclass(frozen=True)
class JudgingInputs:
    """Everything the judging step reads, loaded and validated once."""

    pairs: list[dict[str, Any]]
    statuses: list[dict[str, Any]]
    # Passage text by benchmark_item_id.
    passages: dict[str, str]
    # Items-file provenance for the summary: items_path, recorded_sha256,
    # current_sha256, match and passages_verified.
    items_check: dict[str, Any]
    pair_rubric: dict[str, Section]
    set_rubric: dict[str, Section]
    # Grade (integer) by benchmark_item_id, when present on the item. Missing
    # items are absent from the dict; the plan step treats "no grade" as a
    # missing {grade} placeholder.
    grades: dict[str, int] = field(default_factory=dict)
    # Rubric provenance for the summary, recorded when the rubrics are loaded:
    # {"pair"|"set": {"file": <file name>, "rubric_sha256": <hash>}}.
    rubrics: dict[str, dict[str, str]] = field(default_factory=dict)
    # Per-grade placeholder values the plan step merges with each item's
    # {grade}. Keys are grade integers; values are {placeholder: value} dicts.
    # Empty when no --grade-targets-path is given; v0.2 rubrics don't need it.
    grade_targets: dict[int, dict[str, str]] = field(default_factory=dict)


def _read_numbered_rows(
    path: Path, required_fields: tuple[str, ...]
) -> list[tuple[int, dict[str, Any]]]:
    """Read a run's JSONL file as ``(line_number, row)`` pairs.

    Names the file and line of any unusable row.
    """
    rows = []
    try:
        for line_number, row in read_jsonl(path):
            missing = [field for field in required_fields if field not in row]
            if missing:
                raise JudgingError(
                    f"{path}:{line_number}: missing field(s) {', '.join(missing)}"
                )
            rows.append((line_number, row))
    except JudgingError:
        raise
    except ValueError as exc:
        raise JudgingError(str(exc)) from exc
    return rows


def _read_rows(path: Path, required_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    """Read a run's JSONL file, naming the file and line of any unusable row."""
    return [row for _, row in _read_numbered_rows(path, required_fields)]


def _read_statuses(path: Path) -> list[dict[str, Any]]:
    """Read ``response_status.jsonl``, allowing one row per response.

    The benchmark item score needs exactly one response per
    ``(model, benchmark_item_id)``, so a repeat is an unreadable-run error naming
    both lines. ``extract-pairs`` never writes one.
    """
    first_line: dict[tuple[str, str], int] = {}
    statuses = []
    for line_number, row in _read_numbered_rows(path, STATUS_REQUIRED_FIELDS):
        key = (str(row["model"]), str(row["benchmark_item_id"]))
        if key in first_line:
            raise JudgingError(
                f"{path}:{line_number}: model {key[0]!r} and benchmark item "
                f"{key[1]!r} already appear on line {first_line[key]}"
            )
        first_line[key] = line_number
        statuses.append(row)
    return statuses


def _check_single_run_id(
    pairs: list[dict[str, Any]],
    statuses: list[dict[str, Any]],
    pairs_path: Path,
    status_path: Path,
) -> None:
    """Fail if ``pairs.jsonl`` and ``response_status.jsonl`` carry more than one
    ``run_id``.

    The summary reports one ``run_id`` for the run; without this check it would
    silently pick whichever row sorted first.
    """
    run_ids: set[tuple[str, str]] = set()
    for row in pairs:
        run_ids.add((str(pairs_path), str(row["run_id"])))
    for row in statuses:
        run_ids.add((str(status_path), str(row["run_id"])))
    unique = {rid for _, rid in run_ids}
    if len(unique) > 1:
        shown = ", ".join(repr(r) for r in sorted(unique))
        raise JudgingError(
            f"{pairs_path.parent}: pairs.jsonl and response_status.jsonl hold more "
            f"than one run_id ({shown})"
        )


def _check_response_homogeneity(pairs: list[dict[str, Any]], pairs_path: Path) -> None:
    """Fail if a response's pairs disagree on ``run_id`` or ``text_id``.

    ``_judge_job`` takes these from the first pair of a response, so a silent
    disagreement would attach the first pair's value to every row in the response.
    """
    groups: dict[tuple[str, str], dict[str, set[str]]] = {}
    for pair in pairs:
        key = (str(pair["model"]), str(pair["benchmark_item_id"]))
        state = groups.setdefault(key, {"run_id": set(), "text_id": set()})
        state["run_id"].add(str(pair["run_id"]))
        state["text_id"].add(str(pair["text_id"]))

    for (model, item_id), state in groups.items():
        for field_name in ("run_id", "text_id"):
            values = state[field_name]
            if len(values) > 1:
                shown = ", ".join(repr(v) for v in sorted(values))
                raise JudgingError(
                    f"{pairs_path}: model {model!r}, item {item_id!r} has pair rows "
                    f"with different {field_name} values ({shown})"
                )


def _check_pair_status_consistency(
    pairs: list[dict[str, Any]],
    statuses: list[dict[str, Any]],
    pairs_path: Path,
    status_path: Path,
) -> None:
    """Fail if ``extracted_pairs`` disagrees with the rows actually in ``pairs.jsonl``.

    ``extract-pairs`` writes ``extracted_pairs = len(pairs)`` per response, so a
    disagreement means one of the two files is stale and the benchmark score would
    silently classify responses by the status file without using the real pairs.
    """
    counts: Counter[tuple[str, str]] = Counter()
    for pair in pairs:
        counts[(str(pair["model"]), str(pair["benchmark_item_id"]))] += 1

    status_keys: set[tuple[str, str]] = set()
    for status in statuses:
        key = (str(status["model"]), str(status["benchmark_item_id"]))
        status_keys.add(key)
        try:
            recorded = int(status["extracted_pairs"])
        except (TypeError, ValueError) as exc:
            raise JudgingError(
                f"{status_path}: model {key[0]!r}, item {key[1]!r} has non-integer "
                f"extracted_pairs {status['extracted_pairs']!r}"
            ) from exc
        actual = counts.get(key, 0)
        if recorded != actual:
            raise JudgingError(
                f"{status_path}: model {key[0]!r}, item {key[1]!r} records "
                f"extracted_pairs={recorded} but {pairs_path.name} has {actual} "
                "pair row(s) with that key"
            )

    orphans = sorted(set(counts) - status_keys)
    if orphans:
        model, item = orphans[0]
        raise JudgingError(
            f"{pairs_path}: model {model!r}, item {item!r} has pair row(s) but no "
            f"row in {status_path.name}"
        )


def _load_passages(
    run_dir: Path, items_path: Path | None
) -> tuple[dict[str, str], dict[str, int], dict[str, Any]]:
    """Load passages and check the items file against the hash the run recorded.

    The items file is ``items_path`` if given, else the run's recorded
    ``resolved_config.items_path``. A recorded hash that differs is an error, so
    nothing is judged against passages the run did not use. With no recorded hash
    the passages are used but reported as unverified.
    """
    # Determine items file path
    config_path = run_dir / "config.json"
    resolved: dict[str, Any] = {}

    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise JudgingError(f"Cannot read {config_path}: {exc}") from exc

        resolved = config.get("resolved_config") or {}

    recorded = resolved.get("items_sha256")
    path = items_path or (
        Path(resolved["items_path"]) if resolved.get("items_path") else None
    )
    if path is None:
        raise JudgingError(
            f"No items file: {config_path} records no items_path; pass --items-path."
        )

    # Load items
    try:
        items, current = load_items(path)
    except ConfigError as exc:
        raise JudgingError(str(exc)) from exc

    if recorded and recorded != current:
        raise JudgingError(
            f"Items file {path} has changed since the run: recorded sha256 "
            f"{recorded}, current {current}."
        )

    # Extract passages and grades from items
    passages = {item["benchmark_item_id"]: item["text_content"] for item in items}
    grades = {
        item["benchmark_item_id"]: int(item["grade"])
        for item in items
        if item.get("grade") is not None
    }
    items_check = {
        "items_path": str(path),
        "recorded_sha256": recorded,
        "current_sha256": current,
        "match": (recorded == current) if recorded else None,
        "passages_verified": bool(recorded),
    }
    return passages, grades, items_check


def _load_grade_targets(path: Path) -> dict[int, dict[str, str]]:
    """Load a {grade: {placeholder: value}} mapping from a YAML file.

    Keys are coerced to int; values must be string-keyed string-valued dicts.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise JudgingError(f"Cannot load grade targets {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise JudgingError(f"{path}: grade targets must be a YAML mapping")
    out: dict[int, dict[str, str]] = {}
    for key, value in raw.items():
        try:
            grade = int(key)
        except (TypeError, ValueError) as exc:
            raise JudgingError(f"{path}: grade key {key!r} is not an integer") from exc
        if not isinstance(value, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in value.items()
        ):
            raise JudgingError(
                f"{path}: grade {grade} values must be a mapping of "
                "placeholder name (str) to value (str)"
            )
        out[grade] = dict(value)
    return out


def _load_rubric(path: Path) -> dict[str, Section]:
    """Load a rubric, turning any load failure into a JudgingError."""
    try:
        return load_rubric(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise JudgingError(f"Cannot load rubric {path}: {exc}") from exc


def _rubric_provenance(path: Path) -> dict[str, str]:
    """A rubric's file name and content hash, for the summary."""
    try:
        return {"file": path.name, "rubric_sha256": rubric_sha256(path)}
    except OSError as exc:
        raise JudgingError(f"Cannot load rubric {path}: {exc}") from exc


def load_judging_inputs(
    run_dir: Path,
    items_path: Path | None = None,
    *,
    pair_rubric_path: Path | None = None,
    set_rubric_path: Path | None = None,
    grade_targets_path: Path | None = None,
) -> JudgingInputs:
    """Read and validate everything needed to judge the run in ``run_dir``.

    Reads
    - ``pairs.jsonl``
    - ``response_status.jsonl``
    - items file
    - question-answer pair rubric (``pair_rubric_path`` or ``PAIR_RUBRIC_PATH``)
    - question-answer set rubric (``set_rubric_path`` or ``SET_RUBRIC_PATH``)
    - optional grade targets (``grade_targets_path``); empty when not given

    Raises ``JudgingError`` on any unreadable input or an items-file hash mismatch.
    """
    pairs_path = run_dir / PAIRS_FILENAME
    status_path = run_dir / RESPONSE_STATUS_FILENAME
    pairs = _read_rows(path=pairs_path, required_fields=PAIR_REQUIRED_FIELDS)
    statuses = _read_statuses(status_path)
    _check_pair_status_consistency(pairs, statuses, pairs_path, status_path)
    _check_response_homogeneity(pairs, pairs_path)
    _check_single_run_id(pairs, statuses, pairs_path, status_path)

    passages, grades, items_check = _load_passages(run_dir, items_path)

    pair_rubric_file = pair_rubric_path or PAIR_RUBRIC_PATH
    set_rubric_file = set_rubric_path or SET_RUBRIC_PATH
    grade_targets_file = grade_targets_path or GRADE_TARGETS_PATH
    grade_targets = (
        _load_grade_targets(grade_targets_file) if grade_targets_file.exists() else {}
    )

    return JudgingInputs(
        pairs=pairs,
        statuses=statuses,
        passages=passages,
        items_check=items_check,
        pair_rubric=_load_rubric(pair_rubric_file),
        set_rubric=_load_rubric(set_rubric_file),
        grades=grades,
        # Hashed at load time, so a rubric edited during a long run is not
        # misreported in the summary.
        rubrics={
            "pair": _rubric_provenance(pair_rubric_file),
            "set": _rubric_provenance(set_rubric_file),
        },
        grade_targets=grade_targets,
    )
