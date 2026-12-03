"""Judging step: score a run's extracted pairs with the pair and set rubrics."""

import json
import os
import re
import threading
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import yaml
from phonics_benchmark.config import ConfigError
from rubric_judge import (
    CallAnswer,
    JudgeItem,
    JudgePlan,
    Section,
    assemble_judgment,
    execute_plan,
    load_rubric,
    plan_judgment,
    score_judgment,
)
from rubric_judge.resume import filter_calls

from reading_comprehension_question_generation.items import load_items
from reading_comprehension_question_generation.pairs import (
    PAIRS_FILENAME,
    RESPONSE_STATUS_FILENAME,
)
from reading_comprehension_question_generation.utils import read_jsonl

PAIR_RUBRIC_PATH = Path(__file__).parent / "reading_comp_pair_rubric.yaml"
SET_RUBRIC_PATH = Path(__file__).parent / "reading_comp_set_rubric.yaml"

JUDGMENTS_DIRNAME = "judgments"
STORE_FILENAME = "judge_calls.jsonl"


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


# --- Call-answer store (judgments/<judge-key>/judge_calls.jsonl) -------------------

# Identity, then the call: (kind, model, benchmark_item_id, pair_index, call_key,
# call_sha). Lookup, append and compaction all key entries this way.
StoreKey = tuple[str, str, str, int | None, str, str]

# Entry fields in the order they are written, so a rewrite is byte-stable.
STORE_FIELDS = (
    "judge_model",
    "kind",
    "model",
    "benchmark_item_id",
    "pair_index",
    "call_key",
    "call_sha",
    "data",
    "usage",
)


def judge_key(judge_model: str) -> str:
    """The judge model's folder name under ``judgments/``.

    Mirrors ``phonics_benchmark.runner._model_filename_key``: the safe name, with a
    hash suffix when sanitising changed it. Copied rather than imported because
    that module imports every LLM SDK, and this module stays free of model setup.
    """
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", judge_model).strip("._-")
    if not safe_name:
        safe_name = "model"
    if safe_name == judge_model:
        return safe_name
    suffix = sha256(judge_model.encode("utf-8")).hexdigest()[:8]
    return f"{safe_name}-{suffix}"


def _store_key(job: JudgeJob, call_key: str, call_sha: str) -> StoreKey:
    return (
        job.kind,
        job.model,
        job.benchmark_item_id,
        job.pair_index,
        call_key,
        call_sha,
    )


def _entry_sort_key(key: StoreKey) -> tuple[Any, ...]:
    """Sort by identity then call; a set's ``pair_index`` None sorts as -1."""
    kind, model, item_id, pair_index, call_key, call_sha = key
    index = -1 if pair_index is None else pair_index
    return (kind, model, item_id, index, call_key, call_sha)


def _entry_line(entry: dict[str, Any]) -> str:
    """One store line, with fields in ``STORE_FIELDS`` order."""
    ordered = {field: entry[field] for field in STORE_FIELDS}
    return json.dumps(ordered, ensure_ascii=False) + "\n"


def _valid_entry(entry: Any, judge_model: str) -> bool:
    """Whether a parsed store line is a usable entry for this judge model."""
    if not isinstance(entry, dict) or any(f not in entry for f in STORE_FIELDS):
        return False
    pair_index = entry["pair_index"]
    return (
        entry["judge_model"] == judge_model
        and entry["kind"] in ("pair", "set")
        and isinstance(entry["model"], str)
        and isinstance(entry["benchmark_item_id"], str)
        and (pair_index is None or type(pair_index) is int)
        and isinstance(entry["call_key"], str)
        and isinstance(entry["call_sha"], str)
        and isinstance(entry["data"], dict)
        and (entry["usage"] is None or isinstance(entry["usage"], dict))
    )


class CallStore:
    """Saved successful judge-call answers for one judge model.

    A cache: a line that does not parse, or belongs to another judge model, is
    skipped and counted in ``ignored``, so its call is judged again. That keeps a
    line torn by an interrupted run from blocking the resume. Entries live in
    memory keyed by ``StoreKey``; a later line for the same key replaces an
    earlier one. Appends and lookups are thread-safe.
    """

    def __init__(self, path: Path, judge_model: str) -> None:
        """Load ``path`` if it exists. Never creates the file or its folder."""
        self.path = path
        self.judge_model = judge_model
        self.entries: dict[StoreKey, dict[str, Any]] = {}
        self.ignored = 0
        self._used: set[StoreKey] = set()
        self._lock = threading.Lock()
        self._file = None
        if not path.exists():
            return
        try:
            raw_lines = path.read_bytes().splitlines()
        except OSError as exc:
            raise JudgingError(f"Cannot read {path}: {exc}") from exc
        for raw in raw_lines:
            if not raw.strip():
                continue
            try:
                # Bytes in: invalid UTF-8 raises UnicodeDecodeError, a ValueError.
                entry = json.loads(raw)
            except ValueError:
                self.ignored += 1
                continue
            if not _valid_entry(entry, judge_model):
                self.ignored += 1
                continue
            key = (
                entry["kind"],
                entry["model"],
                entry["benchmark_item_id"],
                entry["pair_index"],
                entry["call_key"],
                entry["call_sha"],
            )
            self.entries[key] = entry

    def lookup(self, job: JudgeJob, call_key: str, call_sha: str) -> CallAnswer | None:
        """The saved answer for this call at this fingerprint, or None."""
        key = _store_key(job, call_key, call_sha)
        with self._lock:
            entry = self.entries.get(key)
            if entry is None:
                return None
            self._used.add(key)
        return CallAnswer(key=call_key, data=entry["data"], usage=entry["usage"])

    def append(
        self, job: JudgeJob, call_key: str, call_sha: str, answer: CallAnswer
    ) -> None:
        """Save a successful answer: one flushed line. Failed answers are skipped."""
        if answer.error is not None or answer.data is None:
            return
        entry = {
            "judge_model": self.judge_model,
            "kind": job.kind,
            "model": job.model,
            "benchmark_item_id": job.benchmark_item_id,
            "pair_index": job.pair_index,
            "call_key": call_key,
            "call_sha": call_sha,
            "data": answer.data,
            "usage": answer.usage,
        }
        line = _entry_line(entry)
        key = _store_key(job, call_key, call_sha)
        with self._lock:
            if self._file is None:
                self._file = self._open_for_append()
            self._file.write(line)
            self._file.flush()
            # Keep the JSON round-tripped copy, so rows built from a fresh answer
            # match rows built from the same answer reloaded on a later run.
            self.entries[key] = json.loads(line)
            self._used.add(key)

    def _open_for_append(self):
        """Open the store for appending, first ending any torn last line.

        A run killed mid-write leaves a last line with no newline. Appending
        straight after it would join the next entry onto it and lose both.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_newline = False
        if self.path.exists() and self.path.stat().st_size > 0:
            with self.path.open("rb") as f:
                f.seek(-1, os.SEEK_END)
                needs_newline = f.read(1) != b"\n"
        handle = self.path.open("a", encoding="utf-8", newline="\n")
        if needs_newline:
            handle.write("\n")
        return handle

    def close(self) -> None:
        """Close the append handle, if one is open."""
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None

    def compact(self) -> None:
        """Rewrite the store with only the entries this run used, sorted.

        Written to a temp file and moved into place with ``os.replace``, so an
        interruption leaves either the old store or the new one.
        """
        self.close()
        with self._lock:
            keys = sorted(self._used, key=_entry_sort_key)
            text = "".join(_entry_line(self.entries[key]) for key in keys)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp_path, self.path)


# --- Judging core -----------------------------------------------------------------

# The judge backend: llm(prompt, *, model, max_tokens, response_schema,
# system_prompt=None) -> record with "response_text". Injected, so this module has
# no model setup and the self-checks can pass a fake.
JudgeLLM = Callable[..., dict[str, Any]]

JUDGMENT_FIELDS = (
    "tags",
    "section_weights",
    "sections",
    "failed_sections",
    "token_usage",
)


@dataclass(frozen=True)
class CompletedJudgeJob:
    """One job's outcome: its output row and how its calls were answered."""

    job: JudgeJob
    row: dict[str, Any]
    calls_reused: int
    calls_made: int  # sent to the judge this run, failures included
    calls_failed: int


@dataclass(frozen=True)
class JudgingResult:
    """Everything the writers and the console need after judging a run."""

    judge_model: str
    out_dir: Path  # judgments/<judge-key>/
    pair_rows: list[dict[str, Any]]
    set_rows: list[dict[str, Any]]
    passage_missing: list[dict[str, Any]]
    store: CallStore
    calls_reused: int
    calls_made: int
    calls_failed: int


def _identity(job: JudgeJob, judge_model: str) -> dict[str, Any]:
    """The row's identity fields, in the spec's order."""
    first = job.pairs[0]
    base = {
        "run_id": first["run_id"],
        "model": job.model,
        "benchmark_item_id": job.benchmark_item_id,
        "text_id": first["text_id"],
    }
    if job.kind == "pair":
        return {
            **base,
            "pair_index": job.pair_index,
            "question": first["question"],
            "answer": first["answer"],
            "parse_status": first["parse_status"],
            "judge_model": judge_model,
        }
    # Every pair of a response carries that response's parse_status.
    return {
        **base,
        "parse_status": first["parse_status"],
        "judged_pairs": len(job.pairs),
        "pair_indexes": [pair["pair_index"] for pair in job.pairs],
        "judge_model": judge_model,
    }


def _judge_job(
    job: JudgeJob, *, store: CallStore, judge_model: str, llm: JudgeLLM
) -> CompletedJudgeJob:
    """Reuse saved answers, run the stale calls, then assemble and score.

    Every successful answer, fresh or reused, is read back from the store, so the
    row is the same whether or not a call ran this time.
    """
    shas = job.plan.call_fingerprints()
    answers: dict[str, CallAnswer] = {}
    for call_key, call_sha in shas.items():
        saved = store.lookup(job, call_key, call_sha)
        if saved is not None:
            answers[call_key] = saved
    reused = len(answers)
    stale = set(shas) - set(answers)

    failed = 0
    if stale:
        fresh = execute_plan(
            filter_calls(job.plan, stale),
            llm=llm,
            judge_model=judge_model,
            on_call_done=lambda call, answer: store.append(
                job, call.key, shas[call.key], answer
            ),
        )
        for call_key, answer in fresh.items():
            saved = store.lookup(job, call_key, shas[call_key])
            if saved is None:
                # Failed: the store skipped it; assembly turns it into N/A rows.
                failed += 1
                answers[call_key] = answer
            else:
                answers[call_key] = saved

    judgment = assemble_judgment(job.plan, answers)
    scores = score_judgment(judgment)
    row = {
        **_identity(job, judge_model),
        **{field: judgment[field] for field in JUDGMENT_FIELDS},
        # Only calls with a saved successful answer, in plan order.
        "call_shas": {
            key: sha
            for key, sha in shas.items()
            if key in answers and answers[key].error is None
        },
        "final_score": scores["final_score"],
        "section_scores": scores["section_scores"],
    }
    return CompletedJudgeJob(job, row, reused, len(stale), failed)


def judge_run(
    run_dir: Path,
    inputs: JudgingInputs,
    *,
    judge_model: str,
    llm: JudgeLLM,
    workers: int = 4,
) -> JudgingResult:
    """Judge every planned pair and set in ``run_dir`` with one judge model.

    ``inputs`` comes from ``load_judging_inputs`` and is loaded first, so an items
    hash mismatch stops before any model setup. Runs ``workers`` judgments at once.
    Successful answers are appended to ``judgments/<judge-key>/judge_calls.jsonl``
    as they arrive, so an interrupted run resumes from them. The store is closed
    but not compacted: the writers compact it once the outputs are written.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    out_dir = run_dir / JUDGMENTS_DIRNAME / judge_key(judge_model)
    store = CallStore(out_dir / STORE_FILENAME, judge_model)
    jobs, passage_missing = build_judge_jobs(inputs)

    def judge(job: JudgeJob) -> CompletedJudgeJob:
        return _judge_job(job, store=store, judge_model=judge_model, llm=llm)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # map keeps job order, which build_judge_jobs already sorted.
            judged = list(pool.map(judge, jobs))
    finally:
        store.close()

    return JudgingResult(
        judge_model=judge_model,
        out_dir=out_dir,
        pair_rows=[j.row for j in judged if j.job.kind == "pair"],
        set_rows=[j.row for j in judged if j.job.kind == "set"],
        passage_missing=passage_missing,
        store=store,
        calls_reused=sum(j.calls_reused for j in judged),
        calls_made=sum(j.calls_made for j in judged),
        calls_failed=sum(j.calls_failed for j in judged),
    )
