"""Tests for the judging step's package: inputs, plans, the call store, the judging
loop and the output writers.

Every judge is the ``FakeJudge`` stand-in from ``conftest.py``; no provider or
network call is made. Rubric edits use temporary copies (``use_rubrics``), never
the committed draft rubrics. Expected criterion and call counts are read from the
loaded rubrics, not hard-coded, so the tests keep working as the drafts change.
The step passes no tags, so a criterion with a ``gating`` tag is recorded in every
row but never sent to the judge; call counts use the criteria that apply.
"""

import json
from pathlib import Path

import pytest
from reading_comprehension_question_generation.judging import (
    JUDGE_SUMMARY_FILENAME,
    JUDGMENTS_DIRNAME,
    PAIR_JUDGMENTS_FILENAME,
    SET_JUDGMENTS_FILENAME,
    STORE_FILENAME,
    CallStore,
    JudgeKind,
    JudgingError,
    JudgingInputs,
    JudgingResult,
    build_judge_jobs,
    build_judge_summary,
    judge_model_key,
    judge_run,
    load_judging_inputs,
    write_judging_outputs,
)
from reading_comprehension_question_generation.judging import inputs as judging_inputs
from reading_comprehension_question_generation.judging import plans as judging_plans
from reading_comprehension_question_generation.pairs import extract_run
from reading_comprehension_question_generation.utils import read_jsonl
from rubric_judge import (
    criterion_applies,
    load_rubric,
    rubric_sha256,
    score_judgment,
)

JUDGE = "judge-x"
OUTPUT_FILES = (
    PAIR_JUDGMENTS_FILENAME,
    SET_JUDGMENTS_FILENAME,
    STORE_FILENAME,
    JUDGE_SUMMARY_FILENAME,
)


def _criteria(rubric) -> list[str]:
    return [c.id for section in rubric.values() for c in section.criteria]


def _applicable(rubric) -> list[str]:
    """Criteria the judge is asked about: gating tested against no tags, as the
    plans pass none (a gated criterion is rubric content, not a code change)."""
    return [
        c.id
        for section in rubric.values()
        for c in section.criteria
        if criterion_applies(c.gating, set())
    ]


def _judge_and_write(run_dir: Path, llm, *, judge_model: str = JUDGE, workers=2):
    """One judging run as the command does it: load, judge, write."""
    inputs = load_judging_inputs(run_dir)
    result = judge_run(
        run_dir, inputs, judge_model=judge_model, llm=llm, workers=workers
    )
    summary = write_judging_outputs(result, inputs)
    return inputs, result, summary


def _output_bytes(run_dir: Path, judge_model: str = JUDGE) -> dict[str, bytes]:
    out = run_dir / JUDGMENTS_DIRNAME / judge_model_key(judge_model)
    return {name: (out / name).read_bytes() for name in OUTPUT_FILES}


def _rows(path: Path) -> list[dict]:
    return [row for _, row in read_jsonl(path)]


# --- utils.read_jsonl ------------------------------------------------------------


def test_read_jsonl_skips_blank_lines_and_numbers_lines_as_an_editor_does(
    tmp_path,
) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n   \n{"a": 2}\n', encoding="utf-8")

    assert list(read_jsonl(path)) == [(1, {"a": 1}), (4, {"a": 2})]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b'{"a": 1}\n{"a": \n', "rows.jsonl:2: invalid JSON"),
        (b'{"a": 1}\n[1, 2]\n', "rows.jsonl:2: not a JSON object"),
        (b'{"a": "\xff"}\n', "rows.jsonl: not valid UTF-8"),
    ],
    ids=["invalid-json", "not-an-object", "invalid-utf8"],
)
def test_read_jsonl_names_the_file_and_line_of_an_unusable_line(
    tmp_path, content, expected
) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_bytes(content)

    with pytest.raises(ValueError, match=expected):
        list(read_jsonl(path))


# --- inputs ----------------------------------------------------------------------


def test_inputs_load_the_run_the_items_passages_and_both_committed_rubrics(
    judging_run,
) -> None:
    run_dir = judging_run()

    inputs = load_judging_inputs(run_dir)

    pair_rubric_path = judging_inputs.PAIR_RUBRIC_PATH
    set_rubric_path = judging_inputs.SET_RUBRIC_PATH
    # AC-017: the committed drafts live in rubrics/v0.3/ and are the rubrics used.
    assert pair_rubric_path.name == "reading_comp_pair_rubric.yaml"
    assert set_rubric_path.name == "reading_comp_set_rubric.yaml"
    assert pair_rubric_path.parent == set_rubric_path.parent
    assert pair_rubric_path.parent.name == "v0.3"
    assert _criteria(inputs.pair_rubric) == _criteria(load_rubric(pair_rubric_path))
    assert _criteria(inputs.set_rubric) == _criteria(load_rubric(set_rubric_path))
    assert inputs.rubrics == {
        "pair": {
            "file": "reading_comp_pair_rubric.yaml",
            "rubric_sha256": rubric_sha256(pair_rubric_path),
        },
        "set": {
            "file": "reading_comp_set_rubric.yaml",
            "rubric_sha256": rubric_sha256(set_rubric_path),
        },
    }
    # 3 + 2 for m-a; m-b's responses (including gone-1, not in the items file)
    # all extract to 0 pairs.
    assert len(inputs.pairs) == 5
    assert len(inputs.statuses) == 5
    # AC-002: the passage is the item's text_content, exactly.
    assert inputs.passages["en-1"] == (
        "A hen sat on a mat. {She} laid an egg – “a big one”."
    )
    assert inputs.items_check["match"] is True
    assert inputs.items_check["passages_verified"] is True
    assert inputs.items_check["recorded_sha256"] == inputs.items_check["current_sha256"]


def test_a_status_row_missing_a_field_names_the_file_line_and_field(
    judging_run,
) -> None:
    run_dir = judging_run()
    path = run_dir / "response_status.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[1])
    # min_pairs is required too: the benchmark item score divides by it.
    del row["min_pairs"], row["extracted_pairs"]
    lines[1] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(JudgingError) as excinfo:
        load_judging_inputs(run_dir)

    assert str(excinfo.value) == (
        f"{path}:2: missing field(s) min_pairs, extracted_pairs"
    )


def test_a_response_on_two_status_rows_is_an_error_naming_both_lines(
    judging_run,
) -> None:
    # The fixture already has en-1 under two models and loads cleanly, so only a
    # repeated (model, benchmark_item_id) is rejected.
    run_dir = judging_run()
    path = run_dir / "response_status.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([*lines, lines[0]]) + "\n", encoding="utf-8")
    first = json.loads(lines[0])

    with pytest.raises(JudgingError) as excinfo:
        load_judging_inputs(run_dir)

    # The item score needs exactly one response per model and benchmark item.
    message = str(excinfo.value)
    assert message.startswith(f"{path}:{len(lines) + 1}: ")
    assert message.endswith("already appear on line 1")
    assert repr(first["model"]) in message
    assert repr(first["benchmark_item_id"]) in message


def test_per_item_placeholders_are_derived_from_prompts_tables(
    judging_run, use_rubrics
) -> None:
    """Each item's judge placeholders come from ``prompts.PAIR_RANGES`` and
    ``prompts.SKILL_MIX`` (the same tables the generation prompt uses). No
    separate grade-targets file is needed; the model-facing prompt and the
    judge-facing rubric share one source.
    """
    from reading_comprehension_question_generation.prompts import (
        judge_skill_mix,
        pair_range,
    )

    # Give one pair-rubric criterion {grade}, {min_pairs}, {max_pairs}, and
    # {skill_mix} tokens so the engine would raise if any were missing.
    def grade_tokens(sections) -> None:
        sections["QuestionAnswerPairRubric"]["criteria"][1]["question"] = (
            "Grade {grade} asks for {min_pairs}-{max_pairs} pairs: {skill_mix}"
        )

    use_rubrics(pair=grade_tokens)
    run_dir = judging_run()

    inputs = load_judging_inputs(run_dir)
    jobs, _ = build_judge_jobs(inputs)

    en_pair_jobs = [
        j for j in jobs if j.kind is JudgeKind.PAIR and j.benchmark_item_id == "en-1"
    ]
    assert en_pair_jobs
    # en-1 is grade 2 in the fixture; placeholders mirror the prompts.py tables.
    # skill_mix comes from the judge-facing JUDGE_SKILL_MIX, not the model-facing
    # SKILL_MIX.
    en_min, en_max = pair_range(2)
    assert en_pair_jobs[0].plan.item.placeholders == {
        "grade": "2",
        "min_pairs": str(en_min),
        "max_pairs": str(en_max),
        "skill_mix": judge_skill_mix(2),
    }
    # The engine substituted the tokens into the modified criterion's question.
    rendered = [
        call.prompt
        for call in en_pair_jobs[0].plan.calls
        if "Grade 2 asks for" in call.prompt
    ]
    assert rendered
    assert (
        f"Grade 2 asks for {en_min}-{en_max} pairs: {judge_skill_mix(2)}" in rendered[0]
    )


def test_rubric_path_overrides_are_used_in_place_of_the_committed_files(
    judging_run, tmp_path
) -> None:
    """Passing ``pair_rubric_path`` / ``set_rubric_path`` to ``load_judging_inputs``
    uses the given files and records their provenance; the committed files are not
    loaded even when both overrides are present.
    """
    run_dir = judging_run()
    custom_dir = tmp_path / "custom_rubrics"
    custom_dir.mkdir()
    pair_copy = custom_dir / "my_pair_rubric.yaml"
    set_copy = custom_dir / "my_set_rubric.yaml"
    pair_copy.write_bytes(judging_inputs.PAIR_RUBRIC_PATH.read_bytes())
    set_copy.write_bytes(judging_inputs.SET_RUBRIC_PATH.read_bytes())

    inputs = load_judging_inputs(
        run_dir, pair_rubric_path=pair_copy, set_rubric_path=set_copy
    )

    assert inputs.rubrics == {
        "pair": {
            "file": "my_pair_rubric.yaml",
            "rubric_sha256": rubric_sha256(pair_copy),
        },
        "set": {
            "file": "my_set_rubric.yaml",
            "rubric_sha256": rubric_sha256(set_copy),
        },
    }
    assert _criteria(inputs.pair_rubric) == _criteria(load_rubric(pair_copy))
    assert _criteria(inputs.set_rubric) == _criteria(load_rubric(set_copy))


def test_extracted_pairs_disagreeing_with_pairs_jsonl_is_an_error(
    judging_run,
) -> None:
    run_dir = judging_run()
    status_path = run_dir / "response_status.jsonl"
    lines = status_path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    key = (row["model"], row["benchmark_item_id"])
    # Bump extracted_pairs past the real pair count.
    row["extracted_pairs"] = row["extracted_pairs"] + 5
    lines[0] = json.dumps(row)
    status_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(JudgingError) as excinfo:
        load_judging_inputs(run_dir)

    message = str(excinfo.value)
    assert repr(key[0]) in message and repr(key[1]) in message
    assert "extracted_pairs" in message
    assert "pairs.jsonl" in message


def test_pairs_jsonl_and_status_disagreeing_on_run_id_is_an_error(
    judging_run,
) -> None:
    run_dir = judging_run()
    status_path = run_dir / "response_status.jsonl"
    lines = status_path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    row["run_id"] = row["run_id"] + "-other"
    lines[0] = json.dumps(row)
    status_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(JudgingError) as excinfo:
        load_judging_inputs(run_dir)

    message = str(excinfo.value)
    assert "run_id" in message
    assert repr(row["run_id"]) in message


def test_pairs_of_one_response_disagreeing_on_text_id_is_an_error(
    judging_run,
) -> None:
    run_dir = judging_run()
    pairs_path = run_dir / "pairs.jsonl"
    lines = pairs_path.read_text(encoding="utf-8").splitlines()
    # Rewrite the first m-a/en-1 pair's text_id so the response disagrees internally.
    for i, line in enumerate(lines):
        row = json.loads(line)
        if row["model"] == "m-a" and row["benchmark_item_id"] == "en-1":
            row["text_id"] = row["text_id"] + "-mutated"
            lines[i] = json.dumps(row)
            break
    pairs_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(JudgingError) as excinfo:
        load_judging_inputs(run_dir)

    message = str(excinfo.value)
    assert "'m-a'" in message and "'en-1'" in message
    assert "text_id" in message


def test_pair_rows_without_a_status_row_are_an_error(judging_run) -> None:
    run_dir = judging_run()
    status_path = run_dir / "response_status.jsonl"
    pairs_path = run_dir / "pairs.jsonl"
    # Drop every status row for m-a/en-1 but leave its pair rows in pairs.jsonl.
    kept = [
        line
        for line in status_path.read_text(encoding="utf-8").splitlines()
        if not (
            (row := json.loads(line))["model"] == "m-a"
            and row["benchmark_item_id"] == "en-1"
        )
    ]
    status_path.write_text("\n".join(kept) + "\n", encoding="utf-8")

    with pytest.raises(JudgingError) as excinfo:
        load_judging_inputs(run_dir)

    message = str(excinfo.value)
    assert str(pairs_path) in message
    assert "'m-a'" in message and "'en-1'" in message
    assert "no row in response_status.jsonl" in message


# --- plans -----------------------------------------------------------------------


def test_every_pair_gets_one_pair_plan_with_its_passage_question_and_answer(
    judging_run,
) -> None:
    inputs = load_judging_inputs(judging_run())

    jobs, _ = build_judge_jobs(inputs)

    pair_jobs = [j for j in jobs if j.kind is JudgeKind.PAIR]
    # AC-001: every pair with a passage, count_mismatch included, exactly once.
    assert [(j.model, j.benchmark_item_id, j.pair_index) for j in pair_jobs] == [
        ("m-a", "en-1", 1),
        ("m-a", "en-1", 2),
        ("m-a", "en-1", 3),
        ("m-a", "sw-1", 1),
        ("m-a", "sw-1", 2),
    ]
    assert [j.pairs[0]["parse_status"] for j in pair_jobs] == ["ok"] * 3 + [
        "count_mismatch"
    ] * 2
    job = pair_jobs[1]
    # One call per applicable pair-rubric criterion (call_per: question).
    assert len(job.plan.calls) == len(_applicable(inputs.pair_rubric))
    assert job.plan.item.text == "Question: Q2 {x}?\nAnswer: A2 é"
    # en-1 is grade 2 in the fixture. Placeholders derive from prompts.py's
    # PAIR_RANGES and SKILL_MIX tables, so {grade}, {min_pairs}, {max_pairs},
    # and {skill_mix} are all present.
    placeholders = job.plan.item.placeholders
    assert placeholders is not None and placeholders["grade"] == "2"
    assert set(placeholders) == {"grade", "min_pairs", "max_pairs", "skill_mix"}
    for call in job.plan.calls:
        # AC-002: passage, question and answer reach the judge verbatim.
        assert inputs.passages["en-1"] in call.prompt
        assert "Q2 {x}?" in call.prompt and "A2 é" in call.prompt
        assert call.system_prompt is None


def test_each_response_gets_one_set_plan_listing_its_pairs_by_pair_index(
    judging_run,
) -> None:
    run_dir = judging_run()
    # Shuffle pairs.jsonl so the plan's ordering, not the file's, is tested.
    path = run_dir / "pairs.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")
    inputs = load_judging_inputs(run_dir)

    jobs, _ = build_judge_jobs(inputs)

    set_jobs = [j for j in jobs if j.kind is JudgeKind.SET]
    assert [(j.model, j.benchmark_item_id, j.pair_index) for j in set_jobs] == [
        ("m-a", "en-1", None),
        ("m-a", "sw-1", None),
    ]
    # AC-004: the response's pairs together, in pair_index order; only the
    # question line carries the number.
    assert set_jobs[1].plan.item.text == (
        "Question 1: Q1 {x}?\nAnswer: A1 é\n\nQuestion 2: Q2 {x}?\nAnswer: A2 é"
    )
    assert [p["pair_index"] for p in set_jobs[0].pairs] == [1, 2, 3]
    assert len(set_jobs[0].plan.calls) == len(_criteria(inputs.set_rubric))
    assert all(
        inputs.passages["en-1"] in call.prompt for call in set_jobs[0].plan.calls
    )


def test_pairs_whose_passage_is_missing_are_set_aside_not_planned(
    write_run_dir, tmp_path
) -> None:
    """An item curated out of the items file after its responses were extracted
    still has pairs in ``pairs.jsonl`` (extraction used the items file as it was
    then). A run with no recorded items hash cannot detect that drift, so judging
    must set those pairs aside rather than judge them against a passage that no
    longer exists.
    """
    items_path = tmp_path / "items.jsonl"
    items = [
        {
            "benchmark_item_id": "dropped-1",
            "text_content": "A passage later dropped from the benchmark.",
            "language": "English",
            "grade": 2,
        },
        {
            "benchmark_item_id": "keep-1",
            "text_content": "A passage that stays.",
            "language": "English",
            "grade": 2,
        },
    ]
    items_path.write_text(
        "".join(json.dumps(item) + "\n" for item in items), encoding="utf-8"
    )
    output = json.dumps(
        [{"question": f"Q{i}?", "answers": [f"A{i}"]} for i in (1, 2, 3)]
    )
    run_dir = write_run_dir(
        tmp_path / "out",
        {"m-a": [{"benchmark_item_id": "dropped-1", "output": output}]},
        items_path=items_path,
    )
    extract_run(run_dir)  # dropped-1 is still in the items file here.

    # Curate dropped-1 out of the benchmark; no hash was recorded, so judging
    # cannot detect this.
    items_path.write_text(json.dumps(items[1]) + "\n", encoding="utf-8")

    inputs = load_judging_inputs(run_dir)
    jobs, passage_missing = build_judge_jobs(inputs)

    assert not [j for j in jobs if j.benchmark_item_id == "dropped-1"]
    assert [
        (p["model"], p["benchmark_item_id"], p["pair_index"]) for p in passage_missing
    ] == [("m-a", "dropped-1", 1), ("m-a", "dropped-1", 2), ("m-a", "dropped-1", 3)]


def test_a_repeated_pair_index_within_a_response_is_an_error(judging_run) -> None:
    run_dir = judging_run()
    pairs_path = run_dir / "pairs.jsonl"
    first = pairs_path.read_text(encoding="utf-8").splitlines()[0]
    first_row = json.loads(first)
    with pairs_path.open("a", encoding="utf-8") as f:
        f.write(first + "\n")
    # Keep response_status.jsonl's extracted_pairs count in sync with pairs.jsonl so
    # that load_judging_inputs' count check passes and the plans-level pair_index
    # duplicate check is what rejects the run.
    status_path = run_dir / "response_status.jsonl"
    status_lines = status_path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(status_lines):
        row = json.loads(line)
        if (
            row["model"] == first_row["model"]
            and row["benchmark_item_id"] == first_row["benchmark_item_id"]
        ):
            row["extracted_pairs"] += 1
            status_lines[i] = json.dumps(row)
            break
    status_path.write_text("\n".join(status_lines) + "\n", encoding="utf-8")
    inputs = load_judging_inputs(run_dir)

    with pytest.raises(JudgingError, match=r"'m-a', item 'en-1' repeats a pair_index"):
        build_judge_jobs(inputs)


# --- --judge-sees per-criterion views -------------------------------------------


def test_judge_sees_flag_routes_pair_criteria_to_view_specific_prompts(
    judging_run,
) -> None:
    """With ``judge_sees=True``, each pair criterion's prompt contains only the
    slice of {passage, question, answers} its PAIR_VIEWS entry declares, and
    the ``You are evaluating {subject}`` sentence matches that view.
    """
    inputs = load_judging_inputs(judging_run(), judge_sees=True)
    jobs, _ = build_judge_jobs(inputs)
    pair_job = next(j for j in jobs if j.kind is JudgeKind.PAIR)
    pair = pair_job.pairs[0]
    passage = inputs.passages[pair_job.benchmark_item_id]

    # The one pair's question and first answer, enough to grep for presence.
    q_marker = pair["question"]
    a_marker = pair["answers"][0]
    passage_marker = passage[:30]

    # Every applicable pair criterion must appear exactly once in the merged
    # plan's calls, in rubric order (sanity vs _merge_sub_plans).
    rubric_ids = [c.id for s in inputs.pair_rubric.values() for c in s.criteria]
    plan_ids = [c.criterion_ids[0] for c in pair_job.plan.calls]
    assert plan_ids == rubric_ids

    for call in pair_job.plan.calls:
        cid = call.criterion_ids[0]
        view = judging_plans.PAIR_VIEWS.get(cid, judging_plans._PAIR_DEFAULT_VIEW)
        prompt = call.prompt
        # Passage, question, answer presence match the view declaration.
        assert (passage_marker in prompt) is ("text" in view), (
            f"{cid}: passage presence does not match view {sorted(view)}"
        )
        assert (q_marker in prompt) is ("question" in view), (
            f"{cid}: question presence does not match view {sorted(view)}"
        )
        assert (a_marker in prompt) is ("answers" in view), (
            f"{cid}: answer presence does not match view {sorted(view)}"
        )
        # Subject sentence matches view (no false claims about answer keys /
        # passage when they are absent).
        assert judging_plans._subject_for_pair_view(view) in prompt, (
            f"{cid}: view-specific subject missing from prompt"
        )


def test_judge_sees_flag_strips_answers_from_set_prompts(judging_run) -> None:
    """With the flag on, set-rubric calls render questions-only text (no
    ``Answer:`` lines) and the subject sentence omits ``and their answer keys``.
    """
    inputs = load_judging_inputs(judging_run(), judge_sees=True)
    jobs, _ = build_judge_jobs(inputs)
    set_job = next(j for j in jobs if j.kind is JudgeKind.SET)

    for call in set_job.plan.calls:
        assert "\nAnswer:" not in call.prompt, (
            "set-rubric prompt must not carry answer lines under judge_sees"
        )
        assert judging_plans.SET_SUBJECT_WITHOUT_ANSWERS in call.prompt
        assert judging_plans.SET_SUBJECT_WITH_ANSWERS not in call.prompt


def test_pair_views_rejects_unsupported_view_combinations() -> None:
    """Adding a PAIR_VIEWS entry that is not in ALLOWED_PAIR_VIEWS must fail
    fast via ``_subject_for_pair_view``; this closes the only other edit path
    (updating PAIR_VIEWS without updating ``_PAIR_SUBJECTS``).
    """
    with pytest.raises(JudgingError, match="No subject sentence defined"):
        judging_plans._subject_for_pair_view(frozenset({"text", "answers"}))


def test_judge_summary_records_view_config(judging_run, fake_judge) -> None:
    """``view_config`` in the summary says whether judge_sees was on and what
    each criterion was shown, so a reader can audit the judgments post hoc.
    Builds the summary directly from inputs/result without writing files, so
    the narrow and full cases do not share a judgments output directory.
    """
    import dataclasses

    run_dir = judging_run()

    # Narrow-view
    narrow = load_judging_inputs(run_dir, judge_sees=True)
    narrow_result = judge_run(
        run_dir, narrow, judge_model=JUDGE, llm=fake_judge(), workers=1
    )
    vc = build_judge_summary(narrow_result, narrow)["view_config"]
    assert vc["judge_sees"] is True
    assert vc["pair_views"]["I2c_no_text_position_references"] == ["question"]
    assert vc["pair_views"]["G5_key_incorrect"] == ["answers", "question", "text"]
    assert vc["set_view"] == ["question", "text"]

    # Full-view against the same inputs (no new fixture dir, no re-mkdir).
    # replace() flips the frozen dataclass's flag without touching anything else.
    full_inputs = dataclasses.replace(narrow, judge_sees=False)
    vc = build_judge_summary(narrow_result, full_inputs)["view_config"]
    assert vc["judge_sees"] is False
    full_view = ["answers", "question", "text"]
    assert all(v == full_view for v in vc["pair_views"].values())
    assert vc["set_view"] == full_view


# --- judging loop, store and outputs ---------------------------------------------


def test_a_first_run_judges_every_call_and_rows_hold_every_criterion_and_score(
    judging_run, fake_judge
) -> None:
    run_dir = judging_run()
    judge = fake_judge(verdicts={"S3_no_repeats": "Yes"})
    inputs = load_judging_inputs(run_dir)
    jobs, _ = build_judge_jobs(inputs)
    planned = sum(len(job.plan.calls) for job in jobs)

    result = judge_run(run_dir, inputs, judge_model=JUDGE, llm=judge, workers=3)

    assert len(judge.calls) == planned
    assert {model for _, model in judge.calls} == {JUDGE}
    assert (result.calls_reused, result.calls_made, result.calls_failed) == (
        0,
        planned,
        0,
    )
    pair_criteria = _criteria(inputs.pair_rubric)
    set_criteria = _criteria(inputs.set_rubric)
    # Only criteria that apply are sent; gated ones are never asked about.
    assert set(judge.criteria_called()) == set(
        _applicable(inputs.pair_rubric) + _applicable(inputs.set_rubric)
    )
    assert len(result.pair_rows) == 5 and len(result.set_rows) == 2
    for row in result.pair_rows:
        assert list(row) == [
            "run_id", "model", "benchmark_item_id", "text_id", "pair_index",
            "question", "answers", "parse_status", "judge_model", "tags",
            "section_weights", "sections", "failed_sections", "token_usage",
            "call_shas", "final_score", "section_scores",
        ]  # fmt: skip
        assert row["run_id"] == "jrun" and row["judge_model"] == JUDGE
        criteria = {
            r["criterion_id"]: r for rows in row["sections"].values() for r in rows
        }
        # AC-003: every pair-rubric criterion, evidence as returned.
        assert list(criteria) == pair_criteria
        # Gates currently declare no ``evidence_items``, so their evidence is a
        # free-text string rather than a structured list.
        assert criteria["G4_question_premise_false"]["evidence"] == fake_judge.QUOTE
        assert row["failed_sections"] == []
        assert len(row["call_shas"]) == len(_applicable(inputs.pair_rubric))
        # The stored score is rubric_judge's score of the stored judgment.
        assert row["final_score"] == score_judgment(row)["final_score"]
        assert row["final_score"] is not None
    count_mismatch = result.pair_rows[3]
    assert (count_mismatch["benchmark_item_id"], count_mismatch["pair_index"]) == (
        "sw-1",
        1,
    )
    assert count_mismatch["parse_status"] == "count_mismatch"
    for row, (item, status, indexes) in zip(
        result.set_rows,
        [("en-1", "ok", [1, 2, 3]), ("sw-1", "count_mismatch", [1, 2])],
        strict=True,
    ):
        assert list(row)[:8] == [
            "run_id", "model", "benchmark_item_id", "text_id", "parse_status",
            "judged_pairs", "pair_indexes", "judge_model",
        ]  # fmt: skip
        # AC-004 / AC-005: set criteria, status and number of pairs judged.
        assert (row["benchmark_item_id"], row["parse_status"]) == (item, status)
        assert (row["judged_pairs"], row["pair_indexes"]) == (len(indexes), indexes)
        assert [
            r["criterion_id"] for rows in row["sections"].values() for r in rows
        ] == set_criteria
        # Set rows fold in the mechanical pair-count check, so rescoring must
        # pass the same scorer to reproduce the stored final_score.
        from reading_comprehension_question_generation.judging.checks import (
            pair_count_scorer as _pair_count_scorer,
        )

        assert (
            row["final_score"]
            == score_judgment(row, extra_section_scorer=_pair_count_scorer)[
                "final_score"
            ]
            > 0
        )


def test_set_judgments_carry_the_pair_count_mechanical_check(
    judging_run, fake_judge
) -> None:
    """Every set judgment gets a ``MechanicalChecks:PairCount`` section scored
    100 when ``extracted`` is inside ``[min, max]`` and 0 otherwise. The
    normalized counts stay on the row so a rescore reproduces the section.
    """
    from reading_comprehension_question_generation.judging.checks import (
        PAIR_COUNT_SECTION_NAME,
        PAIR_COUNT_WEIGHT,
    )

    run_dir = judging_run()
    _, result, _ = _judge_and_write(run_dir, fake_judge())

    # m-a produces two set rows:
    # - en-1 (grade 2, target 3-4) with 3 pairs: in range, score 100.
    # - sw-1 (grade 4, target 4-6) with 2 pairs: below range, score 0.
    set_by_item = {row["benchmark_item_id"]: row for row in result.set_rows}
    en, sw = set_by_item["en-1"], set_by_item["sw-1"]

    # Pair counts are persisted on the row, keyed in min/max/extracted shape.
    assert en["pair_counts"] == {"min": 3, "max": 4, "extracted": 3}
    assert sw["pair_counts"] == {"min": 4, "max": 6, "extracted": 2}

    # The mechanical section lives alongside the LLM-judged section with its
    # declared weight; score is 100 when in range and 0 when not.
    assert en["section_scores"][PAIR_COUNT_SECTION_NAME]["score"] == 100.0
    assert en["section_scores"][PAIR_COUNT_SECTION_NAME]["in_range"] is True
    assert en["section_scores"][PAIR_COUNT_SECTION_NAME]["weight"] == PAIR_COUNT_WEIGHT
    assert sw["section_scores"][PAIR_COUNT_SECTION_NAME]["score"] == 0.0
    assert sw["section_scores"][PAIR_COUNT_SECTION_NAME]["in_range"] is False

    # Rescoring from the stored row reproduces the mechanical section byte-for-byte
    # (the scorer reads pair_counts off the row itself).
    from reading_comprehension_question_generation.judging.checks import (
        pair_count_scorer,
    )

    rescored = score_judgment(en, extra_section_scorer=pair_count_scorer)
    assert (
        rescored["section_scores"][PAIR_COUNT_SECTION_NAME]
        == en["section_scores"][PAIR_COUNT_SECTION_NAME]
    )

    # Pair judgments don't carry pair_counts, so the scorer produces nothing
    # for them.
    assert "pair_counts" not in result.pair_rows[0]
    assert PAIR_COUNT_SECTION_NAME not in result.pair_rows[0]["section_scores"]


def test_a_rerun_with_the_same_judge_makes_no_calls_and_identical_files(
    judging_run, fake_judge
) -> None:
    run_dir = judging_run()
    _judge_and_write(run_dir, fake_judge())
    first = _output_bytes(run_dir)
    judge = fake_judge()

    _, result, _ = _judge_and_write(run_dir, judge, workers=1)

    assert judge.calls == []
    assert result.calls_made == 0
    assert result.calls_reused == sum(
        len(row["call_shas"]) for row in result.pair_rows + result.set_rows
    )
    # AC-015: same bytes, written in a fixed order.
    assert _output_bytes(run_dir) == first


def test_an_interrupted_run_resumes_without_repeating_completed_calls(
    judging_run, fake_judge
) -> None:
    run_dir = judging_run()
    inputs = load_judging_inputs(run_dir)
    jobs, _ = build_judge_jobs(inputs)
    planned = sum(len(job.plan.calls) for job in jobs)
    store_path = run_dir / JUDGMENTS_DIRNAME / judge_model_key(JUDGE) / STORE_FILENAME
    first_plan_calls = len(jobs[0].plan.calls)

    with pytest.raises(fake_judge.Interrupted):
        judge_run(
            run_dir,
            inputs,
            judge_model=JUDGE,
            llm=fake_judge(interrupt_after=first_plan_calls + 2),
            workers=1,
        )
    saved = len(store_path.read_bytes().splitlines())
    assert first_plan_calls <= saved <= first_plan_calls + 2
    # A kill in the middle of writing leaves a torn last line.
    with store_path.open("ab") as f:
        f.write(b'{"judge_model": "judge-x", "kind": "pa')

    judge = fake_judge()
    result = judge_run(run_dir, inputs, judge_model=JUDGE, llm=judge, workers=2)

    assert result.store.ignored == 1
    assert len(judge.calls) == planned - saved
    assert result.calls_reused == saved
    # The torn line did not swallow the entries appended after it.
    reloaded = CallStore(store_path, JUDGE)
    assert (reloaded.ignored, len(reloaded.entries)) == (1, planned)


def test_editing_one_criterion_question_rejudges_only_that_criterion(
    judging_run, fake_judge, use_rubrics
) -> None:
    run_dir = judging_run()
    use_rubrics()
    _judge_and_write(run_dir, fake_judge())
    store_path = run_dir / JUDGMENTS_DIRNAME / judge_model_key(JUDGE) / STORE_FILENAME
    before = {
        (e["kind"], e["benchmark_item_id"], e["pair_index"], e["call_key"]): e[
            "call_sha"
        ]
        for _, e in read_jsonl(store_path)
    }

    # The last criterion the judge is asked about, whatever its name.
    edited_id = _applicable(load_judging_inputs(run_dir).pair_rubric)[-1]

    def reword(sections):
        (criterion,) = [
            c
            for section in sections.values()
            for c in section["criteria"]
            if c["id"] == edited_id
        ]
        criterion["question"] += " Answer for a child who is just learning English."

    use_rubrics(pair=reword)
    judge = fake_judge()
    _, result, _ = _judge_and_write(run_dir, judge)

    # AC-025: one call for the edited criterion in each of the 5 pair plans.
    assert judge.criteria_called() == [edited_id] * 5
    assert result.calls_reused == len(before) - 5
    after = {
        (e["kind"], e["benchmark_item_id"], e["pair_index"], e["call_key"]): e[
            "call_sha"
        ]
        for _, e in read_jsonl(store_path)
    }
    changed = {key for key in before if before[key] != after[key]}
    assert len(changed) == 5 and all(key[3].endswith(edited_id) for key in changed)
    # Compaction kept one entry per current call, none for the old wording.
    assert len(after) == len(before)


def test_a_failed_call_leaves_na_rows_is_not_saved_and_is_retried_next_run(
    judging_run, fake_judge, no_retry_sleep
) -> None:
    run_dir = judging_run()
    failing = "S6_order"
    inputs, result, summary = _judge_and_write(run_dir, fake_judge(fail={failing}))
    (set_section,) = inputs.set_rubric

    # AC-010: the run finishes; each set judgment records the failed section.
    assert result.calls_failed == 2
    for row in result.set_rows:
        assert row["failed_sections"] == [set_section]
        rows = {r["criterion_id"]: r for rows in row["sections"].values() for r in rows}
        assert rows[failing]["response"] == "N/A"
        # AC-014: absent from call_shas and from the store.
        assert not [key for key in row["call_shas"] if key.endswith(failing)]
    store = run_dir / JUDGMENTS_DIRNAME / judge_model_key(JUDGE) / STORE_FILENAME
    assert not [e for _, e in read_jsonl(store) if e["call_key"].endswith(failing)]
    counts = summary["models"]["m-a"]
    assert counts["set_judgments_with_failed_sections"] == 2
    assert (counts["mean_set_score"], counts["sets_scored"]) == (None, 0)
    assert counts["pair_judgments_with_failed_sections"] == 0
    # AC-029: a judge failure leaves the benchmark item unscored, never a low score.
    assert counts["benchmark_item_scores"] == {"en-1": None, "sw-1": None}
    assert counts["benchmark_items_scored"] == 0
    assert counts["benchmark_items_unscored_by_reason"] == {"failed": 2}

    judge = fake_judge()
    _, retried, summary = _judge_and_write(run_dir, judge)

    assert judge.criteria_called() == [failing, failing]
    assert all(row["failed_sections"] == [] for row in retried.set_rows)
    assert summary["models"]["m-a"]["sets_scored"] == 2
    assert summary["models"]["m-a"]["benchmark_items_scored"] == 2
    assert summary["models"]["m-a"]["benchmark_items_unscored_by_reason"] == {}


def test_the_store_ignores_unreadable_lines_and_other_judge_models(
    tmp_path,
) -> None:
    path = tmp_path / STORE_FILENAME
    good = {
        "judge_model": JUDGE,
        "kind": "pair",
        "model": "m-a",
        "benchmark_item_id": "en-1",
        "pair_index": 1,
        "call_key": "S::c1",
        "call_sha": "abc",
        "data": {"c1": "Yes"},
        "usage": None,
    }
    bad = [
        {**good, "judge_model": "other-judge"},
        {**good, "kind": "paragraph"},
        {**good, "pair_index": "1"},
        {**good, "data": "Yes"},
        {k: v for k, v in good.items() if k != "usage"},
        [1, 2],
    ]
    lines = [json.dumps(entry).encode() for entry in [good, *bad]]
    path.write_bytes(b"\n".join([*lines, b"", b"\xff\xfe not utf-8", b"{torn"]))

    store = CallStore(path, JUDGE)

    assert store.ignored == len(bad) + 2
    assert list(store.entries.values()) == [good]
    assert store.entries.popitem()[0].kind is JudgeKind.PAIR


def test_without_a_recorded_items_hash_the_summary_says_passages_not_verified(
    judging_run, fake_judge
) -> None:
    run_dir = judging_run(record_hash=False)

    _, result, summary = _judge_and_write(run_dir, fake_judge())

    # AC-008: judging goes ahead, and the summary says the check was not made.
    assert len(result.pair_rows) == 5
    items_file = summary["items_file"]
    assert items_file["recorded_sha256"] is None
    assert items_file["match"] is None
    assert items_file["passages_verified"] is False
    assert items_file["current_sha256"]
    written = json.loads(
        (result.out_dir / JUDGE_SUMMARY_FILENAME).read_text(encoding="utf-8")
    )
    assert written == summary


def test_a_weight_only_rubric_edit_makes_no_calls_and_rescores(
    judging_run, fake_judge, use_rubrics
) -> None:
    run_dir = judging_run()

    def add_probe(sections):
        # An ungated positive criterion the stand-in judge answers "No", so its
        # weight moves every pair score whatever the drafts hold.
        list(sections.values())[-1]["criteria"].append(
            {
                "id": "weight_probe",
                "question": "Is the question short?",
                "criterion_type": "positive",
                "allows_na": False,
            }
        )

    # A few Yes verdicts so the baseline score is above zero; otherwise the
    # weighted "No" probe has no score to move.
    baseline = {"I1_skill_in_scope": "Yes", "I2_clear": "Yes", "I3_one_answer": "Yes"}

    use_rubrics(pair=add_probe)
    _, first, first_summary = _judge_and_write(run_dir, fake_judge(verdicts=baseline))

    def reweight(sections):
        add_probe(sections)
        list(sections.values())[-1]["criteria"][-1]["weight"] = 3.0

    use_rubrics(pair=reweight)
    judge = fake_judge(verdicts=baseline)
    _, second, second_summary = _judge_and_write(run_dir, judge)

    # AC-025: scoring-only edits cost no judge call but change the written scores.
    assert judge.calls == []
    for before, after in zip(first.pair_rows, second.pair_rows, strict=True):
        assert after["call_shas"] == before["call_shas"]
        assert after["final_score"] < before["final_score"]
        assert after["final_score"] == score_judgment(after)["final_score"]
        last = [r for rows in after["sections"].values() for r in rows][-1]
        assert last["weight"] == 3.0
    assert [r["final_score"] for r in second.set_rows] == [
        r["final_score"] for r in first.set_rows
    ]
    # AC-029: benchmark item scores follow the rescored pairs, still with no call.
    before = first_summary["models"]["m-a"]["benchmark_item_scores"]
    after = second_summary["models"]["m-a"]["benchmark_item_scores"]
    assert list(after) == list(before) == ["en-1", "sw-1"]
    assert all(after[item] < before[item] for item in before)


def test_a_different_judge_model_rejudges_every_call_in_its_own_folder(
    judging_run, fake_judge
) -> None:
    from phonics_benchmark.runner import _model_filename_key

    run_dir = judging_run()
    _, first, _ = _judge_and_write(run_dir, fake_judge())
    first_files = _output_bytes(run_dir)
    other = "provider/Judge Two"
    judge = fake_judge()

    _, second, summary = _judge_and_write(run_dir, judge, judge_model=other)

    # AC-025: nothing is reused across judge models; each gets its own folder.
    planned = sum(len(row["call_shas"]) for row in first.pair_rows + first.set_rows)
    assert len(judge.calls) == planned
    assert {model for _, model in judge.calls} == {other}
    assert second.calls_reused == 0
    assert second.out_dir.name == judge_model_key(other) == _model_filename_key(other)
    assert second.out_dir != first.out_dir
    assert summary["judge_model"] == other
    assert {row["judge_model"] for row in second.pair_rows} == {other}
    assert _output_bytes(run_dir) == first_files  # the first judge's files kept


def test_criteria_and_sections_added_or_removed_in_a_rubric_change_the_rows(
    judging_run, fake_judge, use_rubrics
) -> None:
    run_dir = judging_run()
    removed = {}

    def edit_pair(sections):
        criteria = list(sections.values())[0]["criteria"]
        removed["id"] = criteria.pop(1)["id"]
        criteria.append(
            {
                "id": "pair_new_check",
                "question": "Is the question short enough to say in one breath?",
                "criterion_type": "positive",
            }
        )

    def add_set_section(sections):
        sections["ExtraSetChecks"] = {
            "name": "Extra set checks",
            "call_per": "question",
            "criteria": [
                {
                    "id": "set_extra",
                    "question": "Is every question about the passage?",
                    "criterion_type": "positive",
                }
            ],
        }

    use_rubrics(pair=edit_pair, set=add_set_section)
    judge = fake_judge(verdicts={"pair_new_check": "Yes", "set_extra": "Yes"})

    inputs, result, _ = _judge_and_write(run_dir, judge)

    # AC-018: the edited rubric files alone change the judgments and scores.
    for row in result.pair_rows:
        ids = [r["criterion_id"] for rows in row["sections"].values() for r in rows]
        assert ids == _criteria(inputs.pair_rubric)
        assert removed["id"] not in ids and ids[-1] == "pair_new_check"
        assert row["final_score"] == score_judgment(row)["final_score"]
    for row in result.set_rows:
        assert list(row["sections"]) == list(inputs.set_rubric)
        assert list(row["sections"])[-1] == "ExtraSetChecks"
        assert row["section_scores"]["ExtraSetChecks"]["score"] == 100.0
        assert row["section_weights"]["ExtraSetChecks"] == 1.0


# --- benchmark item scores on hand-built rows -------------------------------------
#
# build_judge_summary is pure arithmetic on written rows, so these cases set exact
# scores and pair counts that the stand-in judge cannot produce.


def _status(item: str, min_pairs: int, extracted: int) -> dict:
    return {
        "run_id": "r",
        "model": "m",
        "benchmark_item_id": item,
        "parse_status": "ok" if extracted >= min_pairs else "count_mismatch",
        "min_pairs": min_pairs,
        "extracted_pairs": extracted,
    }


def _judged(item: str, score: float | None, failed: tuple[str, ...] = ()) -> dict:
    return {
        "model": "m",
        "benchmark_item_id": item,
        "final_score": score,
        "failed_sections": list(failed),
    }


def _model_m_summary(statuses, pair_rows, set_rows) -> dict:
    """Model ``m``'s summary for the given status, pair and set rows."""
    inputs = JudgingInputs(
        pairs=[],
        statuses=statuses,
        passages={},
        items_check={},
        pair_rubric={},
        set_rubric={},
    )
    result = JudgingResult(
        judge_model=JUDGE,
        out_dir=Path("unused"),
        pair_rows=pair_rows,
        set_rows=set_rows,
        passage_missing=[],
        store=None,  # the summary never reads the store
        calls_reused=0,
        calls_made=0,
        calls_failed=0,
    )
    return build_judge_summary(result, inputs)["models"]["m"]


@pytest.mark.parametrize(
    ("min_pairs", "expected"),
    [
        # The spec's worked example: 0.5 * 280 / 5 + 0.5 * 70. The fifth pair,
        # below the grade's minimum, was never extracted and counts as 0.
        pytest.param(5, 63.0, id="spec-example-min-above-extracted"),
        # More pairs extracted than the minimum: divide by the 4 extracted, so
        # the score stays within 0-100 (dividing by 2 would give 105).
        pytest.param(2, 70.0, id="extracted-above-min"),
    ],
)
def test_a_benchmark_item_score_halves_pairs_over_the_larger_count_and_the_set(
    min_pairs: int, expected: float
) -> None:
    pairs = [_judged("b-1", score) for score in (80, 60, 100, 40)]

    summary = _model_m_summary(
        [_status("b-1", min_pairs, 4)], pairs, [_judged("b-1", 70)]
    )

    assert summary["benchmark_item_scores"] == {"b-1": expected}
    assert summary["benchmark_items_scored"] == 1
    assert summary["benchmark_items_unscored_by_reason"] == {}


def test_an_item_both_not_judged_and_failed_is_counted_once_as_not_judged() -> None:
    # Three pairs extracted but only two judged, and one of those failed.
    pairs = [_judged("b-1", 50), _judged("b-1", None, failed=("S",))]

    summary = _model_m_summary([_status("b-1", 3, 3)], pairs, [_judged("b-1", 40)])

    assert summary["benchmark_item_scores"] == {"b-1": None}
    assert summary["benchmark_items_scored"] == 0
    assert summary["benchmark_items_unscored_by_reason"] == {"not_judged": 1}


def _model_m_responses(*responses: tuple[str, object]):
    """Status, pair and set rows for model ``m``, one response per ``(kind, arg)``.

    ``("scored", x)``: one pair and the set both score ``x``, so the item scores
    ``x``. ``("zero", parse_status)``: no pairs extracted. ``("failed", None)``: the
    set judgment has a failed section. ``("not_judged", None)``: its pair was never
    judged. Items are ``b-1``, ``b-2``, ... in order.
    """
    statuses, pair_rows, set_rows = [], [], []
    for n, (kind, arg) in enumerate(responses, start=1):
        item = f"b-{n}"
        if kind == "zero":
            statuses.append({**_status(item, 3, 0), "parse_status": arg})
            continue
        statuses.append(_status(item, 1, 1))
        if kind == "scored":
            pair_rows.append(_judged(item, arg))
            set_rows.append(_judged(item, arg))
        elif kind == "failed":
            pair_rows.append(_judged(item, 50))
            set_rows.append(_judged(item, None, failed=("S",)))
    return statuses, pair_rows, set_rows


@pytest.mark.parametrize(
    ("responses", "item_scores", "benchmark_score", "scored", "unscored"),
    [
        # The spec's worked example: 63.0, 0.0, null (failed) and 81.0 give 48.0.
        # The no_pairs item is a real 0.0 and counts in the mean.
        pytest.param(
            [("scored", 63), ("zero", "no_pairs"), ("failed", None), ("scored", 81)],
            {"b-1": 63.0, "b-2": 0.0, "b-3": None, "b-4": 81.0},
            48.0,
            3,
            {"failed": 1},
            id="spec-example-48",
        ),
        # Nothing scored: null, never 0, so it cannot read as scoring 0 everywhere.
        pytest.param(
            [("zero", "call_error"), ("not_judged", None)],
            {"b-1": None, "b-2": None},
            None,
            0,
            {"call_error": 1, "not_judged": 1},
            id="all-unscored-is-null",
        ),
        # Every response produced no usable pairs: the model's loss, scored 0.0.
        pytest.param(
            [("zero", "parse_failed"), ("zero", "no_pairs")],
            {"b-1": 0.0, "b-2": 0.0},
            0.0,
            2,
            {},
            id="all-zero-pair-is-zero",
        ),
    ],
)
def test_a_benchmark_score_is_the_mean_of_scored_items_or_null_when_none(
    responses, item_scores, benchmark_score, scored, unscored
) -> None:
    statuses, pair_rows, set_rows = _model_m_responses(*responses)

    summary = _model_m_summary(statuses, pair_rows, set_rows)

    # AC-029 / AC-030: item scores, the benchmark score and its coverage counts.
    assert summary["benchmark_item_scores"] == item_scores
    if benchmark_score is None:
        assert summary["benchmark_score"] is None
    else:
        assert summary["benchmark_score"] == benchmark_score
    assert summary["benchmark_items_scored"] == scored
    assert summary["benchmark_items_unscored_by_reason"] == unscored
    assert scored + sum(unscored.values()) == len(statuses)
