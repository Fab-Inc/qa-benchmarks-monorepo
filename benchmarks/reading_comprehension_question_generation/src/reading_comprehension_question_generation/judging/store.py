"""The call-answer store: ``judgments/<judge-key>/judge_calls.jsonl``.

One line per successful judge call, so a rerun reuses every call whose
fingerprint still matches and an interrupted run resumes where it stopped.
"""

import json
import os
import threading
from pathlib import Path
from typing import Any, NamedTuple

from rubric_judge import CallAnswer

from reading_comprehension_question_generation.judging.errors import JudgingError
from reading_comprehension_question_generation.judging.plans import (
    JudgeJob,
    JudgeKind,
)

STORE_FILENAME = "judge_calls.jsonl"


class StoreKey(NamedTuple):
    """Key for one stored judge call

    Lookup, append and compaction all key entries this way. A tuple, so it hashes
    and compares like one; ``pair_index`` is None for a set.
    """

    kind: JudgeKind
    model: str
    benchmark_item_id: str
    pair_index: int | None
    call_key: str
    call_sha: str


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


def _store_key(job: JudgeJob, call_key: str, call_sha: str) -> StoreKey:
    return StoreKey(
        kind=job.kind,
        model=job.model,
        benchmark_item_id=job.benchmark_item_id,
        pair_index=job.pair_index,
        call_key=call_key,
        call_sha=call_sha,
    )


def _entry_sort_key(key: StoreKey) -> StoreKey:
    """``key`` in field order, with a set's ``pair_index`` of None sorted as -1.

    None cannot be compared with an int, so sets sort before their pairs.
    """
    if key.pair_index is None:
        return key._replace(pair_index=-1)
    return key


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
        and entry["kind"] in JudgeKind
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
            # _valid_entry checked the kind, so JudgeKind() cannot fail here.
            key = StoreKey(
                kind=JudgeKind(entry["kind"]),
                model=entry["model"],
                benchmark_item_id=entry["benchmark_item_id"],
                pair_index=entry["pair_index"],
                call_key=entry["call_key"],
                call_sha=entry["call_sha"],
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
