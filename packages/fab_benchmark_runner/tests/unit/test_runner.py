"""The runner's details: checkpoints, parallel models, stale rows, retry checks.

What runs are meant to do is described in ``tests/behaviour``; these tests pin the
mechanics underneath.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from threading import Barrier, Lock
from time import sleep
from typing import Any

import pytest
from fdllm.errors import EmptyLLMResponse, LLMContentFiltered
from mistralai.exceptions import MistralConnectionException
from PIL import Image

from fab_benchmark_runner import (
    ConfigError,
    ImageFiles,
    ModelInput,
    create_experiment,
    execute_run,
    parse_run_config,
    plan_run,
)
from fab_benchmark_runner.experiment import read_experiment
from fab_benchmark_runner.runner import _ModelState, _plan_models

ITEMS = [
    {"benchmark_item_id": f"item-{n}", "prompt": f"Prompt {n}?"} for n in (1, 2, 3)
]


@pytest.fixture
def experiment(tmp_path: Path) -> Path:
    inputs = tmp_path / "inputs.jsonl"
    inputs.write_text("".join(json.dumps(row) + "\n" for row in ITEMS))
    create_experiment(inputs, dest=tmp_path / "exp", benchmark="t", max_tokens=100)
    return tmp_path / "exp"


def _config(experiment: Path, *models: str, **raw: Any):
    return parse_run_config(
        {
            "experiment": str(experiment),
            "models": list(models or ("model-a",)),
            "model_workers": 1,
            **raw,
        },
        base_dir=experiment.parent,
    )


def _echo(model: str, model_input: ModelInput, _max_tokens) -> Mapping[str, Any]:
    return {"output": f"{model}:{model_input.benchmark_item_id}"}


def _rows(experiment: Path, model: str = "model-a") -> list[dict[str, Any]]:
    path = experiment / "responses" / f"responses_{model}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_checkpoints_fire_after_each_chunk_then_the_record(experiment: Path) -> None:
    events: list[str] = []

    def call(model, model_input, max_tokens):
        events.append(f"call:{model_input.benchmark_item_id}")
        return {"output": "x"}

    execute_run(
        _config(experiment, chunk_size=2),
        experiment,
        model_configs={},
        call_model=call,
        registry={},
        on_artifact_write=lambda path: events.append(f"write:{path.name}"),
    )

    assert events == [
        "call:item-1",
        "call:item-2",
        "write:responses_model-a.jsonl",
        "call:item-3",
        "write:responses_model-a.jsonl",
        "write:model-a.json",
    ]


def test_planning_keeps_only_the_status_of_each_stored_result(
    experiment: Path,
) -> None:
    def call(model, model_input, _max_tokens):
        if model_input.benchmark_item_id == "item-2":
            raise MistralConnectionException("down")
        return {"output": f"STORED ANSWER {model}"}

    config = _config(experiment, "model-a", "model-b")
    execute_run(config, experiment, model_configs={}, call_model=call, registry={})

    states = _plan_models(config, read_experiment(experiment), experiment, {})

    assert [state.rows_by_id for state in states.values()] == [None, None]
    assert [sorted(state.statuses.values()) for state in states.values()] == [
        ["error", "success", "success"],
        ["error", "success", "success"],
    ]
    assert "STORED ANSWER" not in repr(states)


def _track_loaded_rows(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Record which models have their rows loaded, and the most at once."""

    tracked: dict[str, Any] = {"loaded": set(), "most": 0, "loads": []}
    load, release = _ModelState.load_rows, _ModelState.release_rows

    def load_rows(self: _ModelState, *, force: bool) -> None:
        load(self, force=force)
        tracked["loads"].append(self.model)
        tracked["loaded"].add(self.model)
        tracked["most"] = max(tracked["most"], len(tracked["loaded"]))

    def release_rows(self: _ModelState) -> None:
        release(self)
        tracked["loaded"].discard(self.model)

    monkeypatch.setattr(_ModelState, "load_rows", load_rows)
    monkeypatch.setattr(_ModelState, "release_rows", release_rows)
    return tracked


def test_one_worker_holds_one_models_rows_at_a_time(
    experiment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracked = _track_loaded_rows(monkeypatch)

    execute_run(
        _config(experiment, "model-a", "model-b", "model-c"),
        experiment,
        model_configs={},
        call_model=_echo,
        registry={},
    )

    assert tracked["loads"] == ["model-a", "model-b", "model-c"]
    assert (tracked["most"], tracked["loaded"]) == (1, set())


def test_only_a_model_that_writes_loads_its_rows(
    experiment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """model-a is done; model-b has a row to retry; model-c has a stale row."""

    def call(model, model_input, _max_tokens):
        if (model, model_input.benchmark_item_id) == ("model-b", "item-2"):
            raise MistralConnectionException("down")
        return {"output": "x"}

    models = ("model-a", "model-b", "model-c")
    execute_run(
        _config(experiment, *models),
        experiment,
        model_configs={},
        call_model=call,
        registry={},
    )
    stale = experiment / "responses" / "responses_model-c.jsonl"
    stale.write_text(stale.read_text() + '{"result_id": "gone"}\n')
    tracked = _track_loaded_rows(monkeypatch)

    result = execute_run(
        _config(experiment, *models, retry_errors=True),
        experiment,
        model_configs={},
        call_model=_echo,
        registry={},
    )

    assert tracked["loads"] == ["model-b", "model-c"]
    assert (result.executed, result.errors) == (1, 0)
    assert "gone" not in stale.read_text()


def test_errors_count_every_models_rows_whether_or_not_it_ran(
    experiment: Path,
) -> None:
    def call(model, model_input, _max_tokens):
        if model_input.benchmark_item_id == "item-2":
            raise MistralConnectionException("down")
        return {"output": "x"}

    execute_run(
        _config(experiment, "model-a"),
        experiment,
        model_configs={},
        call_model=call,
        registry={},
    )

    result = execute_run(
        _config(experiment, "model-a", "model-b"),
        experiment,
        model_configs={},
        call_model=call,
        registry={},
    )

    assert (result.executed, result.reused, result.errors) == (3, 3, 2)


def test_a_null_chunk_size_saves_once_per_model(experiment: Path) -> None:
    writes: list[str] = []

    execute_run(
        _config(experiment, chunk_size=None),
        experiment,
        model_configs={},
        call_model=_echo,
        registry={},
        on_artifact_write=lambda path: writes.append(path.name),
    )

    assert writes == ["responses_model-a.jsonl", "model-a.json"]


def test_a_rerun_with_nothing_to_do_writes_nothing(experiment: Path) -> None:
    execute_run(
        _config(experiment), experiment, model_configs={}, call_model=_echo, registry={}
    )
    writes: list[str] = []

    execute_run(
        _config(experiment),
        experiment,
        model_configs={},
        call_model=_echo,
        registry={},
        on_artifact_write=lambda path: writes.append(path.name),
    )

    assert writes == []


@pytest.mark.parametrize("model_workers", [1, 2])
def test_model_workers_caps_the_models_running_at_once(
    experiment: Path, model_workers: int
) -> None:
    lock = Lock()
    active = maximum = 0

    def call(model, model_input, max_tokens):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        sleep(0.02)
        with lock:
            active -= 1
        return {"output": "x"}

    result = execute_run(
        _config(
            experiment, "model-a", "model-b", "model-c", model_workers=model_workers
        ),
        experiment,
        model_configs={},
        call_model=call,
        registry={},
    )

    assert result.executed == 9
    assert maximum == model_workers


def test_parallel_models_each_call_their_items_in_order(experiment: Path) -> None:
    first_calls = Barrier(2, timeout=2)
    calls: dict[str, list[str]] = {"model-a": [], "model-b": []}

    def call(model, model_input, max_tokens):
        calls[model].append(model_input.benchmark_item_id)
        if model_input.benchmark_item_id == "item-1":
            first_calls.wait()
        return {"output": "x"}

    execute_run(
        _config(experiment, "model-a", "model-b", model_workers=2),
        experiment,
        model_configs={},
        call_model=call,
        registry={},
    )

    assert calls == {
        "model-a": ["item-1", "item-2", "item-3"],
        "model-b": ["item-1", "item-2", "item-3"],
    }


def test_a_failing_model_stops_further_models_from_starting(experiment: Path) -> None:
    started: list[str] = []
    lock = Lock()

    def call(model, model_input, max_tokens):
        with lock:
            if model not in started:
                started.append(model)
        if model == "model-a":
            raise RuntimeError("bug in model-a's handling")
        sleep(0.02)
        return {"output": "x"}

    with pytest.raises(RuntimeError, match="model-a"):
        execute_run(
            _config(experiment, "model-a", "model-b", "model-c", model_workers=2),
            experiment,
            model_configs={},
            call_model=call,
            registry={},
        )

    # model-a and model-b start together on two workers, in either order.
    assert sorted(started) == ["model-a", "model-b"]
    assert len(_rows(experiment, "model-b")) == 3


@pytest.mark.parametrize("error", [KeyError("bug"), ValueError("bug")])
def test_exceptions_other_than_provider_errors_stop_the_run(
    experiment: Path, error: Exception
) -> None:
    def call(*_args):
        raise error

    with pytest.raises(type(error)):
        execute_run(
            _config(experiment),
            experiment,
            model_configs={},
            call_model=call,
            registry={},
        )


def test_fdllm_response_errors_become_error_rows_with_their_stop_reason(
    experiment: Path,
) -> None:
    def call(model, model_input, max_tokens):
        if model_input.benchmark_item_id == "item-1":
            raise EmptyLLMResponse("Empty response", stop_reason="length")
        if model_input.benchmark_item_id == "item-2":
            raise LLMContentFiltered("Refused", stop_reason="content_filter")
        return {"output": "x"}

    result = execute_run(
        _config(experiment), experiment, model_configs={}, call_model=call, registry={}
    )

    assert result.errors == 2
    assert [(r["error_type"], r["stop_reason"]) for r in _rows(experiment)] == [
        ("EmptyLLMResponse", "length"),
        ("LLMContentFiltered", "content_filter"),
        ("", None),
    ]


def test_a_response_cannot_overwrite_the_rows_input_fields(experiment: Path) -> None:
    def call(model, model_input, max_tokens):
        return {
            "output": "x",
            "prompt": "changed",
            "max_tokens": 1,
            "latency_seconds": 2,
        }

    execute_run(
        _config(experiment), experiment, model_configs={}, call_model=call, registry={}
    )

    row = _rows(experiment)[0]
    assert (row["prompt"], row["max_tokens"], row["latency_seconds"]) == (
        "Prompt 1?",
        100,
        2,
    )


def test_model_configs_enter_the_call_ids_so_a_changed_config_reruns_that_model(
    experiment: Path,
) -> None:
    """Old rows of the changed model are dropped at its next write."""

    before = {"model-a": {"Temperature": 0}, "model-b": {"Temperature": 0}}
    after = {"model-a": {"Temperature": 1}, "model-b": {"Temperature": 0}}
    execute_run(
        _config(experiment, "model-a", "model-b"),
        experiment,
        model_configs=before,
        call_model=_echo,
        registry={},
    )

    plan = plan_run(
        _config(experiment, "model-a", "model-b"), experiment, model_configs=after
    )
    execute_run(
        _config(experiment, "model-a", "model-b"),
        experiment,
        model_configs=after,
        call_model=_echo,
        registry={},
    )

    assert [(m.model, m.to_run, m.stale) for m in plan.models] == [
        ("model-a", 3, 3),
        ("model-b", 0, 0),
    ]
    assert len(_rows(experiment, "model-a")) == 3


def test_model_configs_are_recorded_without_secrets(experiment: Path) -> None:
    configs = {"model-a": {"Client_Args": {"api_key": "secret", "base_url": "u"}}}

    execute_run(
        _config(experiment),
        experiment,
        model_configs=configs,
        call_model=_echo,
        registry={},
    )

    record = json.loads((experiment / "models" / "model-a.json").read_text())
    assert record["model_config"] == {"Client_Args": {"base_url": "u"}}


def test_retry_errors_makes_missing_calls_and_refuses_invalid_statuses(
    experiment: Path,
) -> None:
    execute_run(
        _config(experiment), experiment, model_configs={}, call_model=_echo, registry={}
    )
    path = experiment / "responses" / "responses_model-a.jsonl"
    rows = _rows(experiment)

    path.write_text("".join(json.dumps(row) + "\n" for row in rows[:2]))
    retry = _config(experiment, "model-a", "model-b", retry_errors=True)
    plan = plan_run(retry, experiment, model_configs={})
    assert [(m.reused, m.to_run, m.retries) for m in plan.models] == [
        (2, 1, 0),
        (0, 3, 0),
    ]

    rows[2]["call_status"] = "unknown"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ConfigError, match="invalid call_status"):
        plan_run(_config(experiment, retry_errors=True), experiment, model_configs={})


def test_a_model_record_of_another_experiment_is_refused(
    experiment: Path, tmp_path: Path
) -> None:
    execute_run(
        _config(experiment), experiment, model_configs={}, call_model=_echo, registry={}
    )
    record_path = experiment / "models" / "model-a.json"
    record = json.loads(record_path.read_text())
    record["inputs_sha256"] = "other"
    record_path.write_text(json.dumps(record))
    calls = []

    def call(model, model_input, max_tokens):
        calls.append(model_input.benchmark_item_id)
        return {"output": "x"}

    config = _config(experiment, force=True)
    with pytest.raises(ConfigError, match="record of another experiment"):
        plan_run(config, experiment, model_configs={})
    with pytest.raises(ConfigError, match="record of another experiment"):
        execute_run(config, experiment, model_configs={}, call_model=call, registry={})
    assert calls == []


@pytest.fixture
def visual_experiment(tmp_path: Path) -> Path:
    Image.new("RGB", (4, 4), "red").save(tmp_path / "red.png")
    Image.new("RGB", (4, 4), "blue").save(tmp_path / "blue.png")
    rows = [
        {"benchmark_item_id": "v-1", "prompt": "?", "images": [_image("red.png")]},
        {
            "benchmark_item_id": "v-2",
            "prompt": "?",
            "images": [_image("red.png"), _image("blue.png")],
        },
    ]
    inputs = tmp_path / "inputs.jsonl"
    inputs.write_text("".join(json.dumps(row) + "\n" for row in rows))
    create_experiment(inputs, dest=tmp_path / "exp", benchmark="t", max_tokens=100)
    return tmp_path / "exp"


def _image(name: str) -> dict[str, str]:
    return {"uri": name, "detail": "low"}


def test_a_run_with_images_needs_image_files(visual_experiment: Path) -> None:
    with pytest.raises(ConfigError, match="pass image_files"):
        execute_run(
            _config(visual_experiment),
            visual_experiment,
            model_configs={},
            call_model=_echo,
            registry={},
        )
    assert not (visual_experiment / "responses").exists()


def test_the_plan_counts_distinct_images_of_calls_still_to_make(
    visual_experiment: Path, tmp_path: Path
) -> None:
    def fail_v2(model: str, model_input: ModelInput, _max_tokens) -> dict[str, Any]:
        if model_input.benchmark_item_id == "v-2":
            raise MistralConnectionException("down")
        return _echo(model, model_input, _max_tokens)

    image_files = ImageFiles(tmp_path / "copies", experiment_location=visual_experiment)
    config = _config(visual_experiment, "model-a", "model-b")
    assert plan_run(config, visual_experiment, model_configs={}).images_to_send == 2

    execute_run(
        config,
        visual_experiment,
        model_configs={},
        call_model=fail_v2,
        registry={},
        image_files=image_files,
    )

    retry = _config(visual_experiment, "model-a", retry_errors=True)
    assert plan_run(retry, visual_experiment, model_configs={}).images_to_send == 2
    done = _config(visual_experiment, "model-a")
    assert plan_run(done, visual_experiment, model_configs={}).images_to_send == 0
