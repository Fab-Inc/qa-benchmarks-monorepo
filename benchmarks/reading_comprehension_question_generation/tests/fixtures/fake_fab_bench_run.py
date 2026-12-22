"""Test-only bridge into ``fab_benchmark_runner``'s own environment.

``fab_benchmark_runner`` pins a different FDLLM branch than this workspace (see
``fab_bench_subprocess.py``), so rcqg's own tests cannot import it directly either.
This script is run as a subprocess, with ``uv run --project
packages/fab_benchmark_runner``, the same way ``run_fab_bench`` runs the real
``fab-bench`` CLI; unlike the CLI, it calls the library directly with a fake
``call_model``, so ``test_generation_pipeline.py`` can exercise a real local
``fab_benchmark_runner`` experiment end to end with no network or provider call.

Usage: fake_fab_bench_run.py <inputs_path> <dest> <registry_path> <model>
"""

import json
import sys
from pathlib import Path

from fab_benchmark_runner import create_experiment, parse_run_config, run_job
from fab_benchmark_runner.inputs import ModelInput


def _fake_call_model(
    _model_name: str, model_input: ModelInput, _max_tokens: int | None
) -> dict[str, str]:
    pairs = [
        {
            "question": f"Q{i} about {model_input.benchmark_item_id}?",
            "answers": [f"A{i}"],
        }
        for i in (1, 2, 3)
    ]
    return {"output": json.dumps(pairs)}


def main() -> None:
    inputs_path, dest, registry_path, model = sys.argv[1:5]

    create_experiment(
        Path(inputs_path),
        dest=dest,
        benchmark="reading-comprehension-question-generation",
        max_tokens=1000,
    )
    config = parse_run_config(
        {
            "experiment": dest,
            "models": [model],
            "custom_models_path": registry_path,
            "model_workers": 1,
        },
        base_dir=Path.cwd(),
    )
    run_job(
        config,
        workdir=Path(dest).parent / "fab-bench-workdir",
        download_public_registry=False,
        call_model=_fake_call_model,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - reported to the parent process, not raised
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
