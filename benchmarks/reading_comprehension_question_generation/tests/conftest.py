"""Shared fixtures for the rcqg tests.

Workbooks, text files, and run folders are generated into ``tmp_path``. Nothing here
reads the user's local data, calls a provider, or touches the network.
"""

import importlib.util
import json
import threading
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Literal, get_args, get_origin

import pytest
import rubric_judge.engine
import yaml
from openpyxl import Workbook
from pydantic import BaseModel
from reading_comprehension_question_generation.items import load_items
from reading_comprehension_question_generation.judging import inputs as judging_inputs
from reading_comprehension_question_generation.pairs import (
    _rendered_inputs_sha256,
    extract_run,
)
from reading_comprehension_question_generation.prompts import DEFAULT_PROMPT_NAME

BENCHMARK_ROOT = Path(__file__).parents[1]
SCRIPTS_DIR = BENCHMARK_ROOT / "scripts"

# The 17 columns of the workbook's ``Texts`` sheet, in workbook order. Transcribed by
# hand from the template, not derived from the code under test.
WORKBOOK_COLUMNS = [
    "text_id",
    "text_title",
    "text_content",
    "text_type",
    "country_code",
    "language_iso_code",
    "grade",
    "source",
    "source_url",
    "word_count",
    "page_count",
    "source_grade_label",
    "is_adaptation",
    "adaptation_source",
    "has_images",
    "existing_comprehension_questions",
    "notes",
]

# The 15 fields a text record carries: the workbook columns minus the two that are
# deliberately not carried.
CARRIED_FIELDS = [
    name
    for name in WORKBOOK_COLUMNS
    if name not in {"existing_comprehension_questions", "notes"}
]


def _load_script(filename: str) -> ModuleType:
    """Import a script by file path, as the scripts are not an importable package."""
    spec = importlib.util.spec_from_file_location(
        f"rcqg_{filename.removesuffix('.py')}_script", SCRIPTS_DIR / filename
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def ingest_script() -> ModuleType:
    """The ``scripts/ingest_texts.py`` module."""
    return _load_script("ingest_texts.py")


@pytest.fixture(scope="session")
def build_script() -> ModuleType:
    """The ``scripts/build_benchmark_items.py`` module."""
    return _load_script("build_benchmark_items.py")


@pytest.fixture(scope="session")
def build_inputs_script() -> ModuleType:
    """The ``scripts/build_generation_inputs.py`` module."""
    return _load_script("build_generation_inputs.py")


@pytest.fixture()
def workbook_columns() -> list[str]:
    """The 17 workbook columns in order (a copy, so a test may reorder it)."""
    return list(WORKBOOK_COLUMNS)


@pytest.fixture()
def text_row() -> Callable[..., dict[str, Any]]:
    """Return a factory for one synthetic workbook row (all 17 columns)."""

    def make(**overrides: Any) -> dict[str, Any]:
        row: dict[str, Any] = {
            "text_id": "ENG-001",
            "text_title": "The Hen",
            "text_content": "A hen sat on a mat.\nIt laid an egg.",
            "text_type": "Narrative",
            "country_code": "KE",
            "language_iso_code": "en",
            "grade": "2",
            "source": "Synthetic source",
            "source_url": "https://example.org/hen",
            "word_count": "9",
            "page_count": None,
            "source_grade_label": "Grade 2",
            "is_adaptation": "FALSE",
            "adaptation_source": None,
            "has_images": "TRUE",
            "existing_comprehension_questions": "Who sat on the mat?",
            "notes": "A synthetic note.",
        }
        row.update(overrides)
        return row

    return make


@pytest.fixture()
def text_record(
    text_row: Callable[..., dict[str, Any]],
) -> Callable[..., dict[str, Any]]:
    """Return a factory for one synthetic ``texts.jsonl`` record (the 15 fields)."""

    def make(**overrides: Any) -> dict[str, Any]:
        row = text_row(**overrides)
        record = {name: row[name] for name in CARRIED_FIELDS}
        # texts.jsonl holds grade as an integer; the workbook cell is typed text.
        record["grade"] = int(record["grade"])
        return record

    return make


@pytest.fixture()
def write_workbook() -> Callable[..., Path]:
    """Return a writer for a two-sheet workbook shaped like the rcqg template."""

    def write(
        path: Path,
        rows: list[dict[str, Any]],
        *,
        columns: list[str] | None = None,
        sheet_name: str = "Texts",
    ) -> Path:
        workbook = Workbook()
        definitions = workbook.create_sheet("Field Definitions")
        del workbook["Sheet"]
        definitions.append(["field", "definition"])
        sheet = workbook.create_sheet(sheet_name)
        header = columns if columns is not None else WORKBOOK_COLUMNS
        sheet.append(header)
        for row in rows:
            sheet.append([row.get(name) for name in header])
        workbook.save(path)
        return path

    return write


@pytest.fixture()
def write_run_dir() -> Callable[..., Path]:
    """Return a writer for a fab-bench experiment folder holding raw response rows.

    The rows have the fields extraction reads (``experiment_id``, ``model``,
    ``benchmark_item_id``, ``call_status``, ``output``). Extraction reads each item's
    grade from the items file: the caller's ``items_path`` when given, otherwise an
    items file written into the folder from ``grades`` (item id to grade; any id not
    listed gets ``default_grade``). Writes ``experiment.json`` (``fab-bench``'s own
    experiment record, replacing the old ``config.json``), recording ``inputs_sha256``
    when given.
    """

    def write(
        parent: Path,
        rows_by_model: dict[str, list[dict[str, Any]]],
        *,
        experiment_id: str = "run-1",
        items_path: Path | None = None,
        inputs_sha256: str | None = None,
        grades: dict[str, int] | None = None,
        default_grade: int = 3,
    ) -> Path:
        run_dir = parent / experiment_id
        (run_dir / "responses").mkdir(parents=True)
        item_ids = {
            r["benchmark_item_id"] for rows in rows_by_model.values() for r in rows
        }
        for model, rows in rows_by_model.items():
            lines = [
                json.dumps(
                    {
                        "experiment_id": experiment_id,
                        "model": model,
                        "call_status": "success",
                        **row,
                    }
                )
                for row in rows
            ]
            (run_dir / "responses" / f"responses_{model}.jsonl").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
        if items_path is None:
            items_path = run_dir / "items.jsonl"
            items_path.write_text(
                "".join(
                    json.dumps(
                        {
                            "benchmark_item_id": item_id,
                            "text_content": "A passage.",
                            "language": "English",
                            "grade": (grades or {}).get(item_id, default_grade),
                        }
                    )
                    + "\n"
                    for item_id in sorted(item_ids)
                ),
                encoding="utf-8",
            )
        (run_dir / "experiment.json").write_text(
            json.dumps(
                {
                    "benchmark": "reading-comprehension-question-generation",
                    "experiment_id": experiment_id,
                    "inputs_sha256": inputs_sha256,
                    "item_count": len(item_ids),
                    "image_count": 0,
                    "max_tokens": None,
                    "record_format": 1,
                }
            ),
            encoding="utf-8",
        )
        return run_dir

    return write


# --- Judging step fixtures -------------------------------------------------------
#
# A stand-in judge and an extracted run folder for the ``judge-pairs`` tests. The
# judge answers from the response schema it is handed, so it keeps working however
# the draft rubrics change. No provider or network call is made.

# Passages for the judging run. ``en-1`` holds braces and non-ASCII text, which must
# reach the judge verbatim. ``gone-1`` is deliberately absent from the items file.
JUDGING_ITEMS = [
    {
        "benchmark_item_id": "en-1",
        "text_content": "A hen sat on a mat. {She} laid an egg – “a big one”.",
        "language": "English",
        "grade": 2,
    },
    {
        "benchmark_item_id": "sw-1",
        "text_content": "Pili aliona paka.",
        "language": "Kiswahili",
        "grade": 4,
    },
]


def _qa_output(*indexes: int) -> str:
    return json.dumps(
        [{"question": f"Q{i} {{x}}?", "answers": [f"A{i} é"]} for i in indexes]
    )


class JudgeInterrupted(BaseException):
    """Stands in for a kill (Ctrl-C) part way through a judging run."""


class FakeJudge:
    """A stand-in judge ``llm``: answers any rubric_judge response schema.

    Each Yes/No verdict is ``verdicts.get(criterion_id, "No")``; other enumerated
    fields take their first allowed value and free text is a fixed quote. Records
    ``(criterion_ids, judge_model)`` for every invocation. Calls for a criterion in
    ``fail`` raise; once ``interrupt_after`` calls have succeeded, every later call
    raises ``JudgeInterrupted``.
    """

    QUOTE = "A hen sat on a mat – “quoted”."
    Interrupted = JudgeInterrupted

    def __init__(self, verdicts=None, fail=(), interrupt_after=None) -> None:
        self.verdicts = dict(verdicts or {})
        self.fail = set(fail)
        self.interrupt_after = interrupt_after
        self.calls: list[tuple[tuple[str, ...], str]] = []
        self.succeeded = 0
        self._lock = threading.Lock()

    def __call__(
        self, prompt, *, model, max_tokens, response_schema, system_prompt=None
    ) -> dict[str, Any]:
        ids = tuple(response_schema.model_fields)
        with self._lock:
            self.calls.append((ids, model))
            if (
                self.interrupt_after is not None
                and self.succeeded >= self.interrupt_after
            ):
                raise JudgeInterrupted()
            if self.fail & set(ids):
                raise RuntimeError("judge unavailable")
            self.succeeded += 1
        data = {
            name: self._sample(field.annotation, self.verdicts.get(name, "No"))
            for name, field in response_schema.model_fields.items()
        }
        return {
            "response_text": json.dumps(data, ensure_ascii=False),
            "tokens_used": 7,
            "model_version": f"{model}-v1",
        }

    def _sample(self, annotation: Any, verdict: str) -> Any:
        origin = get_origin(annotation)
        if origin is Literal:
            choices = get_args(annotation)
            return verdict if verdict in choices else choices[0]
        if origin is list:
            (inner,) = get_args(annotation)
            return [self._sample(inner, verdict)]
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return {
                name: self._sample(field.annotation, verdict)
                for name, field in annotation.model_fields.items()
            }
        if annotation is str:
            return self.QUOTE
        raise TypeError(f"FakeJudge cannot answer a field of type {annotation!r}")

    def criteria_called(self) -> list[str]:
        """Criterion ids of every invocation, one per call (call_per: question)."""
        return sorted(cid for ids, _ in self.calls for cid in ids)


@pytest.fixture()
def fake_judge() -> type[FakeJudge]:
    """The ``FakeJudge`` class, so a test can build one with its own settings."""
    return FakeJudge


@pytest.fixture()
def no_retry_sleep(monkeypatch) -> None:
    """Skip rubric_judge's 2 s and 4 s backoff between retries of a failed call."""
    no_sleep = SimpleNamespace(sleep=lambda seconds: None)
    monkeypatch.setattr(rubric_judge.engine, "time", no_sleep)


@pytest.fixture()
def judging_run(tmp_path, write_run_dir) -> Callable[..., tuple[Path, Path]]:
    """Return a writer for an extracted experiment folder ready to judge.

    Returns ``(run_dir, items_path)``: the items file lives beside the experiment
    folder, in ``tmp_path`` (matching the real pipeline, where the items file is
    never inside the experiment folder itself), so callers pass ``items_path``
    on to ``load_judging_inputs``/``--items-path`` themselves.

    The experiment is extracted by the real ``extract_run``, so ``pairs.jsonl`` and
    ``response_status.jsonl`` have the shapes judging reads. Responses:

    - ``m-a``: ``en-1`` ok (3 pairs), ``sw-1`` count_mismatch (pairs 1 and 2).
    - ``m-b``: ``en-1`` parse_failed (0 pairs), ``sw-1`` call_error, ``gone-1`` ok
      but absent from the items file (passage missing, 3 pairs).

    ``experiment.json`` records, unless ``record_hash`` is False, the real
    re-rendered-inputs hash of the items file (the same hash ``extract_run``'s own
    staleness check, and ``_load_passages``'s, compute), so ``items_check["match"]``
    is ``True`` by default. The folder also holds ``log.json``.
    """

    def write(
        *, record_hash: bool = True, experiment_id: str = "jrun"
    ) -> tuple[Path, Path]:
        items = tmp_path / "items.jsonl"
        items.write_text(
            "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in JUDGING_ITEMS),
            encoding="utf-8",
        )
        sha = None
        if record_hash:
            loaded_items, _ = load_items(items)
            sha = _rendered_inputs_sha256(loaded_items, DEFAULT_PROMPT_NAME)
        run_dir = write_run_dir(
            tmp_path / "out",
            {
                "m-a": [
                    {"benchmark_item_id": "en-1", "output": _qa_output(1, 2, 3)},
                    {"benchmark_item_id": "sw-1", "output": _qa_output(1, 2)},
                ],
                "m-b": [
                    {"benchmark_item_id": "en-1", "output": "no json here"},
                    {"benchmark_item_id": "sw-1", "call_status": "error"},
                    {"benchmark_item_id": "gone-1", "output": _qa_output(1, 2, 3)},
                ],
            },
            experiment_id=experiment_id,
            items_path=items,
            inputs_sha256=sha,
        )
        extract_run(run_dir, items)
        (run_dir / "log.json").write_text('{"events": []}\n', encoding="utf-8")
        return run_dir, items

    return write


@pytest.fixture()
def use_rubrics(monkeypatch, tmp_path) -> Callable[..., None]:
    """Point the judging step at edited copies of the draft rubrics.

    ``use_rubrics(pair=edit, set=edit)`` loads each committed rubric, applies the
    optional ``edit(sections)`` to the parsed YAML, writes the copy into
    ``tmp_path`` and patches the path ``load_judging_inputs`` reads. The committed
    rubric files are never modified.
    """

    def use(pair=None, set=None) -> None:  # noqa: A002 - mirrors the rubric names
        for attr, edit in (("PAIR_RUBRIC_PATH", pair), ("SET_RUBRIC_PATH", set)):
            original = getattr(judging_inputs, attr)
            sections = yaml.safe_load(original.read_text(encoding="utf-8"))
            if edit is not None:
                edit(sections)
            copy = tmp_path / "rubrics" / original.name
            copy.parent.mkdir(exist_ok=True)
            copy.write_text(
                yaml.safe_dump(sections, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            monkeypatch.setattr(judging_inputs, attr, copy)

    return use
