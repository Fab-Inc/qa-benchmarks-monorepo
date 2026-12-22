"""``run_fab_bench`` itself, for real: a real subprocess, no network or provider call.

Every other test replaces ``run_fab_bench`` with a fake (see ``test_cmd.py``), so this
is the one place its actual subprocess call is exercised, the same way DEV-009's own
self-check first confirmed it (``fab-bench --help`` and a bad subcommand).
"""

from reading_comprehension_question_generation.fab_bench_subprocess import (
    FAB_BENCHMARK_RUNNER_DIR,
    run_fab_bench,
)


def test_fab_benchmark_runner_dir_resolves_to_the_real_package() -> None:
    assert FAB_BENCHMARK_RUNNER_DIR.is_dir()
    assert (FAB_BENCHMARK_RUNNER_DIR / "pyproject.toml").is_file()


def test_run_fab_bench_returns_fab_benchs_own_exit_code() -> None:
    assert run_fab_bench(["--help"]) == 0
    assert run_fab_bench(["not-a-real-command"]) != 0
