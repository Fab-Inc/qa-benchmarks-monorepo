"""Judging step: score a run's extracted pairs with the pair and set rubrics."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from phonics_benchmark.config import ConfigError
from rubric_judge import JudgeItem, JudgePlan, Section, load_rubric, plan_judgment

from reading_comprehension_question_generation.items import load_items
from reading_comprehension_question_generation.pairs import (
    PAIRS_FILENAME,
    RESPONSE_STATUS_FILENAME,
)
from reading_comprehension_question_generation.utils import read_jsonl

PAIR_RUBRIC_PATH = Path(__file__).parent / "reading_comp_pair_rubric.yaml"
SET_RUBRIC_PATH = Path(__file__).parent / "reading_comp_set_rubric.yaml"


PAIR_REQUIRED_FIELDS = (
    "run_id",
    "model",
    "benchmark_item_id",
    "text_id",
    "pair_index",
    "question",
    "answer",
    "parse_status",
)
STATUS_REQUIRED_FIELDS = (
    "run_id",
    "model",
    "benchmark_item_id",
    "parse_status",
    "extracted_pairs",
)

# For judge instructions
CONTEXT_HEADER = "PASSAGE (the text the questions are about):"
PAIR_SUBJECT = (
    "a reading comprehension question and its answer key, "
    "written about the passage above"
)
SET_SUBJECT = (
    "a whole set of reading comprehension questions and their answer keys, "
    "written about the passage above"
)


class JudgingError(ValueError):
    """Raised when a run cannot be judged.
    Use the message to state the file and problem."""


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


@dataclass(frozen=True)
class JudgeJob:
    """One judgment to make: a plan plus the identity its rows and stored calls use."""

    kind: Literal["pair", "set"]
    model: str
    benchmark_item_id: str
    pair_index: int | None  # None for a set
    pairs: list[dict[str, Any]]  # the one pair, or the whole set in pair_index order
    plan: JudgePlan


def _read_rows(path: Path, required_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    """Read a run's JSONL file, naming the file and line of any unusable row."""
    rows = []
    try:
        for line_number, row in read_jsonl(path):
            missing = [field for field in required_fields if field not in row]
            if missing:
                raise JudgingError(
                    f"{path}:{line_number}: missing field(s) {', '.join(missing)}"
                )
            rows.append(row)
    except JudgingError:
        raise
    except ValueError as exc:
        raise JudgingError(str(exc)) from exc
    return rows


def _load_passages(
    run_dir: Path, items_path: Path | None
) -> tuple[dict[str, str], dict[str, Any]]:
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

    # Extract passages from items
    passages = {item["benchmark_item_id"]: item["text_content"] for item in items}
    items_check = {
        "items_path": str(path),
        "recorded_sha256": recorded,
        "current_sha256": current,
        "match": (recorded == current) if recorded else None,
        "passages_verified": bool(recorded),
    }
    return passages, items_check


def _load_rubric(path: Path) -> dict[str, Section]:
    """Load a rubric, turning any load failure into a JudgingError."""
    try:
        return load_rubric(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise JudgingError(f"Cannot load rubric {path}: {exc}") from exc


def load_judging_inputs(run_dir: Path, items_path: Path | None = None) -> JudgingInputs:
    """Read and validate everything needed to judge the run in ``run_dir``.

    Reads
    - ``pairs.jsonl``
    - ``response_status.jsonl``
    - items file
    - question-answer pair rubric
    - question-answer set rubric

    Raises ``JudgingError`` on any unreadable input or an items-file hash mismatch.
    """
    pairs = _read_rows(
        path=run_dir / PAIRS_FILENAME, required_fields=PAIR_REQUIRED_FIELDS
    )

    statuses = _read_rows(
        path=run_dir / RESPONSE_STATUS_FILENAME, required_fields=STATUS_REQUIRED_FIELDS
    )

    passages, items_check = _load_passages(run_dir, items_path)

    return JudgingInputs(
        pairs=pairs,
        statuses=statuses,
        passages=passages,
        items_check=items_check,
        pair_rubric=_load_rubric(PAIR_RUBRIC_PATH),
        set_rubric=_load_rubric(SET_RUBRIC_PATH),
    )


def _context_text(passage: str) -> str:
    """The judge's context: the header, then the passage exactly as stored."""
    return f"{CONTEXT_HEADER}\n{passage}"


def _pair_text(pair: dict[str, Any]) -> str:
    """The text judged for one pair."""
    return f"Question: {pair['question']}\nAnswer: {pair['answer']}"


def _set_text(pairs: list[dict[str, Any]]) -> str:
    """The text judged for a set: one block per pair, numbered by ``pair_index``.

    Numbering by ``pair_index`` to keep the numbers the same as in ``pairs.jsonl``.
    """
    return "\n\n".join(
        f"Question {pair['pair_index']}: {pair['question']}\nAnswer: {pair['answer']}"
        for pair in pairs
    )


def build_judge_jobs(
    inputs: JudgingInputs,
) -> tuple[list[JudgeJob], list[dict[str, Any]]]:
    """Plan judge scoring so we have
      - one pair judgment per question-answer pair
      - one set judgment per response (set of question-answer pairs sharing ``model``
        and ``benchmark_item_id``)

    Returns a tuple of:
      - the planned judge jobs, sorted by model, item id, then the response's pairs
        in ``pair_index`` order -> re-runs of judgments will have the same order
      - the list of question-answer pairs whose passage is missing

    ``placeholders`` stays None so braces in a passage or answer reach the judge
    verbatim; tags, system prompt and max_tokens stay at rubric_judge's defaults.
    """
    # Group pairs by (model, benchmark_item_id) to plan judgments per response.
    responses: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for pair in inputs.pairs:
        responses[(pair["model"], pair["benchmark_item_id"])].append(pair)

    jobs: list[JudgeJob] = []
    passage_missing: list[dict[str, Any]] = []

    for (model, item_id), qa_pairs in sorted(
        responses.items(), key=lambda entry: (str(entry[0][0]), str(entry[0][1]))
    ):  # sorted by model, then item_id
        qa_pairs = sorted(qa_pairs, key=lambda pair: pair["pair_index"])
        indexes = [pair["pair_index"] for pair in qa_pairs]

        # check for pair index duplicates
        if len(set(indexes)) != len(indexes):
            raise JudgingError(
                f"{PAIRS_FILENAME}: model {model!r}, item {item_id!r} repeats a "
                f"pair_index: {indexes}"
            )

        # check if the passage for this benchmark item exists
        passage = inputs.passages.get(item_id)
        if passage is None:
            passage_missing.extend(qa_pairs)
            continue

        # build context for the passage
        context = _context_text(passage)
        for pair in qa_pairs:
            # per-pair judgment
            plan = plan_judgment(
                JudgeItem(text=_pair_text(pair), context=context),
                rubric=inputs.pair_rubric,
                subject=PAIR_SUBJECT,
            )
            jobs.append(
                JudgeJob("pair", model, item_id, pair["pair_index"], [pair], plan)
            )

        # per-set judgment
        set_plan = plan_judgment(
            JudgeItem(text=_set_text(qa_pairs), context=context),
            rubric=inputs.set_rubric,
            subject=SET_SUBJECT,
        )
        jobs.append(JudgeJob("set", model, item_id, None, qa_pairs, set_plan))

    return jobs, passage_missing
