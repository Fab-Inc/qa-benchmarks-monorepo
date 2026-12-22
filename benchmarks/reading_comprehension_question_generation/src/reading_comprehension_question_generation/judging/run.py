"""The judging loop: reuse saved answers, judge the rest, assemble and score."""

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from rubric_judge import CallAnswer, assemble_judgment, execute_plan, score_judgment
from rubric_judge.resume import filter_calls

from reading_comprehension_question_generation.judging.checks import (
    PAIR_COUNT_SECTION_NAME,
    PAIR_COUNT_WEIGHT,
    pair_count_scorer,
    pair_counts_for_status,
)
from reading_comprehension_question_generation.judging.inputs import JudgingInputs
from reading_comprehension_question_generation.judging.plans import (
    JudgeJob,
    JudgeKind,
    build_judge_jobs,
    judge_sees_enabled,
)
from reading_comprehension_question_generation.judging.store import (
    STORE_FILENAME,
    CallStore,
)


def judgments_dirname() -> str:
    """Name of the per-run output directory: ``judgments`` by default, or
    ``judgments-sees`` when ``RCQG_JUDGE_SEES`` is on so the per-view outputs
    can coexist with a previous full-context run for diffing. Reads the env
    on every call so tests can toggle via ``monkeypatch.setenv``.
    """
    return "judgments-sees" if judge_sees_enabled() else "judgments"


# The judge backend:
# llm(prompt, *, model, max_tokens, response_schema, system_prompt=None) \
#   -> record with "response_text".
JudgeLLM = Callable[..., dict[str, Any]]

JUDGMENT_FIELDS = (
    "tags",
    "section_weights",
    "sections",
    "failed_sections",
    "token_usage",
)


def judge_model_key(judge_model: str) -> str:
    """The judge language model's folder name under ``judgments/``.

    Mirrors ``phonics_benchmark.runner._model_filename_key``: the safe name, with a
    hash suffix when sanitising changed it. Copied rather than imported because
    that module imports every LLM SDK, and this package stays free of model setup.
    """
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", judge_model).strip("._-")
    if not safe_name:
        safe_name = "model"
    if safe_name == judge_model:
        return safe_name
    suffix = sha256(judge_model.encode("utf-8")).hexdigest()[:8]
    return f"{safe_name}-{suffix}"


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
    out_dir: Path  # judgments/<judge-model-key>/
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
    if job.kind == JudgeKind.PAIR:
        return {
            **base,
            "pair_index": job.pair_index,
            "question": first["question"],
            "answers": first["answers"],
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
    job: JudgeJob,
    *,
    store: CallStore,
    judge_model: str,
    llm: JudgeLLM,
    pair_counts: dict[str, int] | None = None,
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
            # only rerun stale calls
            filter_calls(job.plan, stale),
            llm=llm,
            judge_model=judge_model,
            on_call_done=lambda call, answer: store.append(
                job, call.key, shas[call.key], answer
            ),
            # Jobs are parallelised by the outer pool in judge_run; each job runs its
            # own calls sequentially so total provider concurrency stays at ``workers``.
            max_workers=1,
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
    # Set judgments carry the normalized {min, max, extracted} pair counts so the
    # mechanical check in checks.py can score "did the model produce the
    # requested number of pairs" alongside the LLM-judged sections. Pair
    # judgments get no extra section, so the scorer returns None for them.
    if pair_counts is not None:
        judgment["pair_counts"] = dict(pair_counts)
    scores = score_judgment(judgment, extra_section_scorer=pair_count_scorer)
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
    # Persist pair_counts on the set row so a later rescore can reproduce the
    # mechanical check without reloading response_status.jsonl. Also record the
    # mechanical section's default weight in the section_weights snapshot so a
    # YAML-driven rescore (load_weights) can override it like any other section.
    if pair_counts is not None:
        row["pair_counts"] = dict(pair_counts)
        row["section_weights"] = {
            **row["section_weights"],
            PAIR_COUNT_SECTION_NAME: PAIR_COUNT_WEIGHT,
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
    Successful answers are appended to
    ``judgments/<judge-model-key>/judge_calls.jsonl`` as they arrive, so an
    interrupted run resumes from them. The store is closed
    but not compacted: the writers compact it once the outputs are written.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")

    out_dir = run_dir / judgments_dirname() / judge_model_key(judge_model)
    store = CallStore(out_dir / STORE_FILENAME, judge_model)
    jobs, passage_missing = build_judge_jobs(inputs)

    # One pair-count snapshot per (model, benchmark_item_id) for the mechanical
    # set-level check. The statuses have already been validated as one row per
    # key in load_judging_inputs, so no collisions are possible here.
    pair_counts_by_key: dict[tuple[str, str], dict[str, int]] = {}
    for status in inputs.statuses:
        counts = pair_counts_for_status(status)
        if counts is not None:
            pair_counts_by_key[
                (str(status["model"]), str(status["benchmark_item_id"]))
            ] = counts

    def judge(job: JudgeJob) -> CompletedJudgeJob:
        kwargs: dict[str, Any] = {
            "store": store,
            "judge_model": judge_model,
            "llm": llm,
        }
        if job.kind is JudgeKind.SET:
            kwargs["pair_counts"] = pair_counts_by_key.get(
                (job.model, job.benchmark_item_id)
            )
        return _judge_job(job, **kwargs)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # map keeps job order, which build_judge_jobs already sorted.
            judged = list(pool.map(judge, jobs))
    finally:
        store.close()

    return JudgingResult(
        judge_model=judge_model,
        out_dir=out_dir,
        pair_rows=[j.row for j in judged if j.job.kind == JudgeKind.PAIR],
        set_rows=[j.row for j in judged if j.job.kind == JudgeKind.SET],
        passage_missing=passage_missing,
        store=store,
        calls_reused=sum(j.calls_reused for j in judged),
        calls_made=sum(j.calls_made for j in judged),
        calls_failed=sum(j.calls_failed for j in judged),
    )
