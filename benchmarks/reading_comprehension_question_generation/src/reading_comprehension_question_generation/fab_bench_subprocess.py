"""The one place rcqg shells out to the standalone ``fab_benchmark_runner`` package.

``fab_benchmark_runner`` pins FDLLM to its own ``dev`` branch, which would conflict with
this workspace's ``main`` pin if imported directly (see the package's own README). rcqg
never imports it; every ``fab-bench``-wrapping command instead runs ``fab-bench`` as a
separate subprocess, in that package's own environment, through this one function.
"""

import subprocess
from pathlib import Path

# The monorepo root, computed from this file's location rather than the current working
# directory, so --project resolves to an absolute path whatever folder the rcqg command
# itself was invoked from (matching DEFAULT_DATA_ROOT's convention in cmd.py).
FAB_BENCHMARK_RUNNER_DIR = (
    Path(__file__).resolve().parents[4] / "packages" / "fab_benchmark_runner"
)


def run_fab_bench(args: list[str]) -> int:
    """Run ``fab-bench <args>`` in ``fab_benchmark_runner``'s own environment.

    Inherits stdio, so ``fab-bench``'s own progress output and errors stream straight
    to the console. Runs in the caller's current working directory (``uv run
    --project`` only changes which project's environment is used, not the process's
    cwd), so relative ``--dest``/``--config``/``--inputs``/``--env-path`` arguments
    resolve the same way the existing ``--env-path ../../.env`` convention already
    does. Returns the subprocess's exit code; this function does not parse or
    interpret ``fab-bench``'s own output.
    """
    result = subprocess.run(
        ["uv", "run", "--project", str(FAB_BENCHMARK_RUNNER_DIR), "fab-bench", *args]
    )
    return result.returncode
