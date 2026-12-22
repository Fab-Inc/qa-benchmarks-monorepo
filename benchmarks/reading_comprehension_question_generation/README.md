# Reading Comprehension Question Generation Benchmark (rcqg)

A benchmark that gives a model a short reading passage and asks it to write
question-and-answer pairs about it, then scores those pairs with an LLM judge against an
expert rubric. This package covers the whole path: reading the passages, running the
models, pulling the pairs out of their responses, and judging them.

The generation run step and its results sync run on the standalone
`packages/fab_benchmark_runner` package's `fab-bench` CLI: this package's prompts are
pre-rendered into a `fab-bench` inputs file and run as a `fab-bench` experiment, as a
separate subprocess in that package's own environment (see [Running](#running)). What is
specific to this package is the data pipeline, the prompt, and the pair extraction.

## Pipeline

Six commands, run from this folder
(`benchmarks/reading_comprehension_question_generation`):

```mermaid
flowchart LR
    A["workbook (.xlsx)"] -->|"ingest_texts.py"| B["texts.jsonl"]
    B -->|"build_benchmark_items.py"| C["benchmark_items.jsonl"]
    C -->|"build_generation_inputs.py"| D["inputs.jsonl"]
    D -->|"create-experiment"| E["experiment"]
    E -->|"run-experiment"| F["responses"]
    F -->|"extract-pairs"| G["pairs"]
```

1. **Ingest** one language's workbook into text records:

   ```bash
   uv run python scripts/ingest_texts.py --language english \
       --workbook data/english/raw/<your workbook>.xlsx
   ```

1. **Build items** from the text records:

   ```bash
   uv run python scripts/build_benchmark_items.py --language english
   ```

1. **Build inputs**: render each item's prompt into a `fab-bench` inputs file:

   ```bash
   uv run python scripts/build_generation_inputs.py --language english
   ```

1. **Create the experiment**: store the inputs file so any number of models can run on
   it, now or later:

   ```bash
   uv run rcqg create-experiment --inputs data/english/inputs.jsonl \
       --dest outputs/example-experiment --max-tokens 30000
   ```

1. **Run** the models over the experiment (a run config names the experiment folder and
   the models; see [Running](#running)):

   ```bash
   uv run rcqg run-experiment --config configs/example.json
   ```

1. **Extract** the Q&A pairs from the raw responses:

   ```bash
   uv run rcqg extract-pairs --experiment-dir outputs/example-experiment \
       --items-path data/english/benchmark_items.jsonl
   ```

1. **Judge** the Q&A pairs:

   ```bash
   uv run rcqg judge-pairs --run-dir outputs/example-experiment \
       --judge-model <judge-model> --env-path ../../.env
   ```

`rcqg` is a short name for `reading-comprehension-question-generation`; both work.

## Data

Data is kept per language, one workbook per language. Four workbook fields drive the
pipeline (`text_id`, `text_content`, `language_iso_code`, and `grade`); the rest are
descriptive. See [data/README.md](data/README.md) for the fields.

```text
data/<language>/
├── raw/<workbook>.xlsx       the filled-in workbook (not in git)
├── templates/                the blank-format data-entry workbook
├── texts.jsonl               one record per text, 15 fields (not in git)
├── benchmark_items.jsonl     one item per text, 4 fields (not in git)
└── inputs.jsonl              one rendered prompt per item, for fab-bench (not in git)
```

**Nothing under `data/` is committed except `data/README.md` and the workbook in
`templates/`**, and run outputs are ignored too. Passages are not published from this
repository.

## The prompt and the pair range

The prompt template is `question_generation` in
`src/reading_comprehension_question_generation/prompts.yaml`. It is rendered ahead of
the run, from only the passage, the language name, and the grade, by
`scripts/build_generation_inputs.py` (use `--prompt-name` to pick another template key);
`fab-bench` stores the rendered prompt once per item and echoes it onto every response
row. Editing the template changes the rendered prompt and so the experiment's identity
(`fab-bench` hashes the inputs file): rebuild the inputs file and create a new
experiment to use a changed template, since an existing experiment's stored inputs never
change.

The prompt sets the scene: a child reads the passage, then a teacher asks the questions
aloud and the child answers aloud in their own words. It asks for the questions and
answers to be written in the passage's language, for a number of pairs **between a
minimum and a maximum** that depends on the text's grade, and for three kinds of
question, each targeting a different comprehension skill: stated in the passage
(literal), joining two ideas (text-connecting), and working it out (gap-filling). A
question's `answers` may hold more than one correct answer. The output format is a JSON
array of objects, each with a `question` string and an `answers` array of one or more
strings, with nothing before or after it. The bounds are inclusive:

| Grade | Pairs asked for |
| ----- | --------------- |
| 1     | 2 to 3          |
| 2     | 3 to 4          |
| 3     | 3 to 5          |
| 4     | 4 to 6          |

The table is `PAIR_RANGES` in `prompts.py`. It is the only place a range is set: the
prompt, the item-building check, the parser, and extraction all read it. No run config
key or command-line option changes it, and changing a range is a code change that also
changes the prompt, so earlier cached responses are not reused. Only grades 1 to 4 have
a range. Ingestion accepts any positive whole number, but `build_benchmark_items.py`
fails on a text with another grade, naming its `text_id` and grade, and writes no items
file. `SKILL_MIX`, keyed the same way, sets the per-grade question-kind mix.

## Running

`create-experiment` and `run-experiment` are thin wrappers: each builds the equivalent
`fab-bench` command line and runs it as a subprocess,
`uv run --project packages/fab_benchmark_runner fab-bench <args>`, from the same working
directory the `rcqg` command itself runs from. `fab-bench`'s own progress output and
errors stream straight to the console; this package never imports `fab_benchmark_runner`
itself.

```bash
uv run rcqg create-experiment --inputs data/english/inputs.jsonl \
    --dest outputs/example-experiment --max-tokens 30000
```

- `--dest` is a local folder or a `gs://` URI. Creating the same experiment again (same
  inputs and destination) changes nothing; a folder holding a different experiment is
  refused.
- `--experiment-id` names the experiment (it does not have to match the destination
  folder's name) and defaults to a short hash of its contents.
- `--max-tokens` is required: a number, or `none` for no limit. It never changes after
  creation; to raise it, create the experiment again in another folder.

```bash
uv run rcqg run-experiment --config configs/example.json
```

A run config names the experiment and the models to run; `configs/example.json` is a
starting point (its `models` entry is a placeholder):

```json
{
  "experiment": "../outputs/example-experiment",
  "models": ["your-registered-model-name"],
  "custom_models_path": "../../../custom_models.yaml",
  "env_path": "../../../.env",
  "chunk_size": 20,
  "model_workers": 4
}
```

(paths in a config file resolve against the config's own folder, so `../outputs/...`
here means `outputs/` in this benchmark folder, the same `outputs/example-experiment`
the `create-experiment` example above creates.)

- Responses are cached, so rerunning a finished experiment does nothing. Use `--force`
  to rerun everything or `--retry-errors` to rerun only failed calls (not combinable).
- `chunk_size` is how many calls per model between checkpoints; `model_workers` is how
  many models run in parallel.
- Without `custom_models_path`/`custom_models_uri`, the public `custom_models.yaml` is
  refreshed automatically before the run.
- Both commands work fully locally: a local `--dest` and a local `experiment` path in
  the run config need no GCS bucket or cloud credentials.

`upload-results`/`fetch-results` wrap
`fab-bench upload-experiment`/`fab-bench fetch-results` to sync a local experiment to or
from GCS; both are optional.

### Results layout

```text
<experiment-dir>/
├── experiment.json                        what defines the experiment; only max_tokens changes
├── inputs.jsonl                           the stored, rendered prompts, one per item
├── responses/responses_<model>.jsonl      one row per call, with the raw output
└── models/<model>.json                    that model's settings and run history
```

## Extracting pairs

`extract-pairs` reads an experiment's raw responses and writes three files into the
experiment folder (reruns overwrite them). It takes a required `--experiment-dir` and a
required `--items-path`.

| File                      | Contents                                                                                                                                                                 |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `pairs.jsonl`             | one row per extracted pair: model, `text_id`, `pair_index`, `question`, `answers` (a list), status, and the `min_pairs` and `max_pairs` the response was checked against |
| `response_status.jsonl`   | one row per response: `call_status`, `parse_status`, `status_detail`, `min_pairs`, `max_pairs`, and the extracted pair count                                             |
| `extraction_summary.json` | the grade-to-range table, then per model: responses, total pairs, counts by status; and whether the items file is unchanged                                              |

Response rows do not record the grade, so extraction reads it from the items file named
by `--items-path`: `fab-bench` has no notion of a benchmark's items file, so there is no
default to fall back to. A missing or unreadable items file fails extraction, naming the
file and writing nothing, because no response has a range without it. A response whose
item is not in the file, or whose item has a grade outside 1 to 4, is different: it is
reported per response as `no_pair_range`, like a failed call, rather than stopping the
run. Extraction also re-renders every item's prompt (the same way
`build_generation_inputs.py` does) and compares its hash with the experiment's own
recorded `inputs_sha256`, warning, not failing, when `benchmark_items.jsonl` was edited
(or the inputs file rebuilt) after the experiment was created.

The parser takes the last JSON array in the response that holds at least one valid pair.
It skips code fences, preamble, and trailing text, and removes `<think>` blocks. A valid
pair is an object with a non-blank string `question` and an `answers` list of one or
more non-blank strings. The check is strict: if one entry in `answers` is blank or not a
string, the whole element is not a pair, and the parser never drops an entry or rewrites
the list. A bare string in `answers`, a missing or empty list, or a response in the old
single `answer` form gives no pair. In `pairs.jsonl`, `answers` stays a JSON array and
is never joined into one string. Each response gets one status:

| `parse_status`   | Meaning                                                                             |
| ---------------- | ----------------------------------------------------------------------------------- |
| `ok`             | the number of valid pairs is within the grade's range                               |
| `count_mismatch` | the number is outside that range; the pairs are kept and flagged, not cut           |
| `no_pairs`       | an array was found but none of its elements is a valid pair                         |
| `parse_failed`   | no JSON array could be read (including an empty response)                           |
| `call_error`     | the model call failed, so there was nothing to parse                                |
| `no_pair_range`  | the item is not in the items file, or has a grade outside 1 to 4; not parsed either |

A `no_pair_range` row's `min_pairs` and `max_pairs` are null and `status_detail` says
why (for example `item 'P007' is not in the items file`); every other row's
`status_detail` is null. A `call_error` row still gets its range filled when the item
has a supported grade.

Parse problems are reported, not fatal: `extract-pairs` prints per-model counts, the
total count of `no_pair_range` responses when there are any, and exits 0. Nothing
retries a bad response or decides what to do with a flagged one; that rule belongs to
whoever builds the judge, who can filter on `parse_status`.

## Smoke test

Run one model on one text to check the whole path. You need a filled workbook with one
text in `data/<language>/raw/` (kept local, never committed) and an API key in `.env`
for the provider you pick.

```bash
cd benchmarks/reading_comprehension_question_generation
uv run python scripts/ingest_texts.py --language english \
    --workbook data/english/raw/<your workbook>.xlsx
uv run python scripts/build_benchmark_items.py --language english
uv run python scripts/build_generation_inputs.py --language english
uv run rcqg create-experiment --inputs data/english/inputs.jsonl \
    --dest outputs/smoke --max-tokens 30000
cat > outputs/smoke-run.json <<'EOF'
{
  "experiment": "smoke",
  "models": ["<model-name>"],
  "env_path": "../../../.env"
}
EOF
uv run rcqg run-experiment --config outputs/smoke-run.json
uv run rcqg extract-pairs --experiment-dir outputs/smoke \
    --items-path data/english/benchmark_items.jsonl
```

A good result is `ok=1` for the model in the last command's output, with a pair count
inside the range for the text's grade (see the table above); open
`outputs/smoke/pairs.jsonl` to read the pairs. A `count_mismatch` or parse status is
reported, not an error. Everything here is local: no GCS bucket or cloud credentials are
needed, only the provider API key in `.env` for the model you pick.

### Opt-in test with a real model

`tests/test_smoke_integration.py` runs the same path with one real model. It is marked
`integration` and never runs in CI: it skips unless `RCQG_SMOKE_MODEL` names the model
to call. It reads the first workbook in `data/english/raw/`, or the file named by
`RCQG_SMOKE_WORKBOOK`, and the API key from the repo-root `.env`, or the file named by
`RCQG_SMOKE_ENV_PATH`. It writes only into a temporary folder, so your local data is
untouched. The run needs network access and makes one call per text in the workbook.

```bash
RCQG_SMOKE_MODEL=<model-name> uv run pytest -m integration \
    benchmarks/reading_comprehension_question_generation/tests/test_smoke_integration.py
```

It passes when every response is `ok` with a count inside its grade's range, or carries
an explicit failure status.

## Judging

`judge-pairs` judges each pair with `reading_comp_pair_rubric.yaml` and each response's
whole set with `reading_comp_set_rubric.yaml`. Responses with no extracted pairs are not
sent to the judge. Passages come from the items file recorded in the run's
`config.json`; use `--items-path` to point elsewhere.

> [!NOTE] The committed `reading_comp_pair_rubric.yaml` and
> `reading_comp_set_rubric.yaml` are placeholders. The actual rubric will land in a
> later PR.

Each judge model writes to its own folder. A rerun reuses any stored call whose judge
prompt and model are unchanged, so editing a rubric re-judges only what it affects. An
interrupted run picks up where it stopped.

`judge_summary.json` scores each benchmark item (one response) on a 0–100 scale.

```text
item score = 0.5 × sum(pair scores) / max(min_pairs, extracted) + 0.5 × set score
```

`min_pairs` is the floor of the pair-count range the model was asked for (from the items
file, by grade). Dividing by `max(min_pairs, extracted)` penalises a model that produces
fewer pairs than the floor: each missing pair counts as 0 against the denominator.
Overproducing above the floor is not penalised — the divisor just grows with
`extracted`.

> [!NOTE] The 0.5/0.5 weights are placeholders.

- `parse_failed` and `no_pairs` items score 0.
- `call_error` items (the generation call failed), `no_pair_range` items (the item has
  no pair range because it is missing from the items file or has an unsupported grade),
  items with no passage, and items with a failed judgment are unscored. They are counted
  under `benchmark_items_unscored_by_reason`.
- `benchmark_score` is the mean over scored items for now. It is `null` when no item is
  scored.

## Results layout after extraction and judging

```text
<experiment-dir>/
├── experiment.json, inputs.jsonl, models/<model>.json
├── responses/responses_<model>.jsonl          raw output, one row per call
├── pairs.jsonl                                one row per extracted pair
├── response_status.jsonl                      one row per response, with parse_status
├── extraction_summary.json
└── judgments/<judge-model>/
    ├── pair_judgments.jsonl
    ├── set_judgments.jsonl
    ├── judge_calls.jsonl                      every successful judge call
    └── judge_summary.json                     per-model scores
```
