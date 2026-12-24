# Fab Benchmarks Monorepo

This is a monorepo for new benchmarks, specifically the QA Facility text-based
benchmarks.

It contains:

- `packages/fab_benchmark_publisher`: shared GCS helpers, and the writer, checker and
  uploader of benchmark results in the results schema (see "Writing and uploading
  results" below).
- `packages/decodability`: standalone scaffolding for language-specific decodability
  tooling.
- `benchmarks/phonics_benchmark`: benchmark-specific package for the phonics benchmark.
- `benchmarks/decodable_text_generation`: the decodable text generation benchmarks
  (child and curriculum), reusing the phonics run harness.
- `benchmarks/reading_comprehension_question_generation`: the reading comprehension
  question generation benchmark (passage in, Q&A pairs out), reusing the phonics run
  harness, with an LLM judge that scores the pairs.
- `benchmarks/linguistic_knowledge_benchmark`: benchmark-specific package for the
  linguistic knowledge benchmark.

The benchmark packages are currently cookiecutter-style placeholders with only a CLI
module and CLI tests.

## Installation

This project uses [uv](https://docs.astral.sh/uv/) as its Python package and project
manager. If you don't already have uv installed, follow the
[uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/).

This project enforces a minimum required uv version via the `[tool.uv] required-version`
line of the root `pyproject.toml`. So please update your uv if required, and especially
if you are experiencing any errors.

Once uv is installed, clone this project and change into its directory, then run:

```bash
uv sync --all-packages
```

This installs the project and all dependencies (including an appropriate Python version)
into a hidden `.venv` virtual environment folder at the project root. The
`--all-packages` flag ensures nested workspace dependencies are included too.

To run the benchmarks against real models, you will need to copy `.env.example` to
`.env` (in the monorepo root) by running

```sh
cp .env.example .env
```

and then fill in the API keys for any model providers you intend to use. Ask the project
leads for the appropriate keys if you need them.

## Development

### Pre-commit hooks

For developers contributing to this project, please run

```sh
uv run pre-commit install
```

which will set up the pre-commit hooks that enforce code quality by running automated
checks and fixes — formatting, linting, end-of-file fixes, etc. — defined in
`.pre-commit-config.yaml`.

Note: Despite the name, this `install` step doesn't install pre-commit itself (uv did
that during `uv sync`) — it just adds a git hook to your local `.git/`. So you need to
run it in every new project, even if you've used pre-commit elsewhere before. Editing
the config later doesn't require re-running — changes are picked up automatically.

### Tests

To run all tests:

```bash
uv run pytest
```

You are encouraged to run tests before committing and especially before pushing. CI/CD
runs the same suite, but catching failures locally is faster and cleaner.

### IDE setup & type checking

For full IDE support (autocomplete, type checking, code navigation, etc.), point your
editor at the project's Python interpreter, located at `.venv/bin/python` (on
macOS/Linux) or `.venv\Scripts\python.exe` (on Windows). To do this in VS Code, open the
command palette and run **Python: Select Interpreter**, then choose the entry inside
`.venv`.

This project aims to pass type checks at Pylance's **standard** level, so please set
`"python.analysis.typeCheckingMode": "standard"` in your VS Code settings (or **strict**
if you prefer). If you use a different type checker, configure a comparable level of
strictness. This is not currently CI-enforced but may be in future.

### Writing and uploading results (results schema)

Each benchmark's results are written as three files, `<benchmark>_metadata.json`,
`<benchmark>_metric_data.csv` and `<benchmark>_response_data.csv`, and uploaded to
`gs://fab-benchmarks-hub/benchmarks/<benchmark>/dt=YYYY-MM-DD/`. The leaderboard website
is built from these files by another repo; nothing here publishes to it. The format is
described in `results_schema.md`, and the decision in ADR 0001, both in
[fab-benchmarks-configs, branch `tmp/results-schema`, `docs/`](https://github.com/Fab-Inc/fab-benchmarks-configs/tree/tmp/results-schema/docs).

Each benchmark folder has:

- `results_config.json`, hand-written: its benchmarks (e.g. `LK-en`, `LK-sw`), their
  subsets, and the metrics they report.
- `scripts/write_results_files.py`: reads the benchmark's own outputs and writes the
  three files of each benchmark to `results/<folder>/<benchmark>/`, with
  `fab_benchmark_publisher.results_files` (`write_results_files` from item-level rows,
  or `write_aggregated_files` from per-model summaries).

Then one shared command checks the files against the schema and uploads them. Errors (a
missing file, wrong columns, unknown slugs, non-numeric values, duplicate rows) stop it
with nothing uploaded. Warnings (e.g. metadata out of date with the config, values
outside the metric's range) are printed and the upload goes on.

```bash
# LK-en and LK-sw, from the judged responses -> results/linguistic-knowledge/
uv run python benchmarks/linguistic_knowledge_benchmark/scripts/write_results_files.py
# DA-en and DA-sw, from the phonics run's summaries on GCS -> results/phonics/
uv run python benchmarks/phonics_benchmark/scripts/write_results_files.py

# check and upload (drop --dry-run to upload)
uv run python -m fab_benchmark_publisher.upload_results --dry-run \
    --config benchmarks/linguistic_knowledge_benchmark/results_config.json \
    --results-dir results/linguistic-knowledge
uv run python -m fab_benchmark_publisher.upload_results --dry-run \
    --config benchmarks/phonics_benchmark/results_config.json \
    --results-dir results/phonics
```

To add a benchmark: write its `results_config.json`, write its
`scripts/write_results_files.py` (copy the closer of LK's, from item rows, or phonics',
from per-model summaries), then upload with the command above. Uploading needs write
access to the bucket (see "GCP local setup").

### GCP local setup

To publish results to GCS from your local machine, you need the
[gcloud CLI](https://cloud.google.com/sdk/docs/install). Once installed, run once:

```sh
gcloud auth application-default login
```

and sign in with your Google account. This stores Application Default Credentials that
`google-auth` uses automatically when `storage.Client()` is created, so the scripts need
no code change and nothing in `.env`. Run the command again when the credentials expire.
Your account needs access to the buckets you use: read access to read benchmark runs,
and "Storage Object Admin" to upload results (uploads can overwrite files). Ask the
project leads if you lack it.

This is the recommended setup for now. Other options exist, such as impersonating a
service account. In production, GitHub Actions handles authentication directly.

Each benchmark has its own GCS bucket. Bucket config lives in a benchmark-specific
`.env` file rather than the repo root. For the phonics benchmark:

```sh
cp benchmarks/phonics_benchmark/.env.example benchmarks/phonics_benchmark/.env
```

Then fill in `BUCKET_NAME` (ask the project leads for the value).

To verify your full GCS setup, run the integration tests:

```sh
uv run pytest -m integration
```

The tests load both `.env` files automatically. A passing run confirms your credentials
can reach the bucket.

### Common development commands:

```sh
# Install dependencies (e.g. after editing pyproject.toml or switching branch)
uv sync --all-packages

# Run tests
uv run pytest

# Run tests with coverage
uv run pytest --cov

# Run pre-commit checks (staged files only)
uv run pre-commit

# Run pre-commit checks (all files)
uv run pre-commit run -a

# Format code
uv run ruff format .

# Check and fix linting issues
uv run ruff check --fix .
```

## Dependency Model

New benchmark packages use the shared packages as a workspace dependency (defined in
root-level `pyproject.yaml`):

```toml
[tool.uv.sources]
fab-benchmark-publisher = { workspace = true }
```

Old standalone repositories can depend on the shared package via a Git subdirectory
dependency:

```toml
[project]
dependencies = [
  "fab-benchmark-publisher",
]

[tool.uv.sources]
fab-benchmark-publisher = {
  git = "https://github.com/Fab-Inc/fab-benchmarks-monorepo.git",
  subdirectory = "packages/fab_benchmark_publisher",
  tag = "publisher-v0.1.0"
}
```

To update the dependency to a newer version, update the `tag` and then run

```bash
uv sync --upgrade-package fab-benchmark-publisher
```
