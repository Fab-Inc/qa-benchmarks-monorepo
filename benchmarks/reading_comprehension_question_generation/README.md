# Reading Comprehension Question Generation Benchmark (rcqg)

A benchmark that gives a model a short reading passage and asks it to write
question-and-answer pairs about it, then scores those pairs with an LLM judge against an
expert rubric. This package covers the whole path: reading the passages, running the
models, pulling the pairs out of their responses, and judging them.

It reuses the `phonics_benchmark` run harness (config, checkpointed runner, caching, GCS
sync), as `decodable_text_generation` does. See the phonics README for the shared run
and config behaviour. What is specific to this package is the data pipeline, the prompt,
and the pair extraction.

## Pipeline

Five commands, run from this folder
(`benchmarks/reading_comprehension_question_generation`):

```mermaid
flowchart LR
    A["workbook (.xlsx)"] -->|"ingest_texts.py"| B["texts.jsonl"]
    B -->|"build_benchmark_items.py"| C["benchmark_items.jsonl"]
    C -->|"run-generation"| D["responses"]
    D -->|"extract-pairs"| E["pairs"]
    E -->|"judge-pairs"| F["judgments"]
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

1. **Run** the models:

   ```bash
   uv run rcqg run-generation --language english --models <model-name> \
       --run-id my-run --output-dir outputs --env-path ../../.env
   ```

1. **Extract** the Q&A pairs from the raw responses:

   ```bash
   uv run rcqg extract-pairs --run-id my-run --output-dir outputs
   ```

1. **Judge** the Q&A pairs:

   ```bash
   uv run rcqg judge-pairs --run-id my-run --output-dir outputs \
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
└── benchmark_items.jsonl     one item per text, 4 fields (not in git)
```

**Nothing under `data/` is committed except `data/README.md` and the workbook in
`templates/`**, and run outputs are ignored too. Passages are not published from this
repository.

## The prompt and the pair range

The prompt template is `question_generation` in
`src/reading_comprehension_question_generation/prompts.yaml`. It is rendered at run time
from only the passage, the language name, and the grade, and the rendered prompt is
saved in every result row. Editing the template changes the prompt and so the cache
identity: earlier cached responses are not reused for the new prompt. Use
`--prompt-name` to pick another template key.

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

Run from a config file or from command-line options. `configs/example.json` is a
starting point; its `models` entry is a placeholder.

```bash
uv run rcqg run-generation --config configs/example.json
```

The options match `decodable_text_generation`: `--run-id`, `--timestamped-output`,
`--models` (comma-separated or a JSON array) or repeated `--model`, `--output-dir`,
`--items-path`, `--custom-models-path`, `--skip-models-download`, `--env-path`,
`--prompt-name`, `--max-tokens`, `--chunk-size`, `--model-workers`, `--force`,
`--retry-errors`, and `--results-dest`. `upload-results` and `fetch-results` are the
phonics ones, unchanged.

- `--items-path` defaults to `data/<language>/benchmark_items.jsonl` in this folder.
- Responses are cached, so rerunning a finished run does nothing. Use `--force` to rerun
  everything or `--retry-errors` to rerun only failed calls.
- Set `--max-tokens` (the example uses 30000) so reasoning models do not run out of room
  before they answer.
- Before a run the CLI downloads the latest shared `custom_models.yaml` unless you pass
  `--skip-models-download`; then it uses the file at `--custom-models-path` (the shared
  repo-root file by default).

### Results layout

```text
<output-dir>/<run-id>/
├── config.json               resolved config, items hash, per-model settings
├── log.json
└── responses/responses_<model>.jsonl     one row per text, with the raw output
```

## Extracting pairs

`extract-pairs` reads a run's raw responses and writes three files into the run folder
(reruns overwrite them). It takes `--run-id` with `--output-dir`, or `--run-dir`.

| File                      | Contents                                                                                                                                                                 |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `pairs.jsonl`             | one row per extracted pair: model, `text_id`, `pair_index`, `question`, `answers` (a list), status, and the `min_pairs` and `max_pairs` the response was checked against |
| `response_status.jsonl`   | one row per response: `call_status`, `parse_status`, `status_detail`, `min_pairs`, `max_pairs`, and the extracted pair count                                             |
| `extraction_summary.json` | the grade-to-range table, then per model: responses, total pairs, counts by status; and whether the items file is unchanged                                              |

Response rows do not record the grade, so extraction reads it from the items file: the
path recorded in the run's `config.json`, or `--items-path` (needed when the run used a
`gs://` path or the file has moved). A missing or unreadable items file fails
extraction, naming the file and writing nothing, because no response has a range without
it. A response whose item is not in the file, or whose item has a grade outside 1 to 4,
is different: it is reported per response as `no_pair_range`, like a failed call, rather
than stopping the run. Extraction uses the items file as it is now, so rebuilding it
with different grades after a run changes the ranges used; the hash warning flags a
rebuilt file.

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
uv run rcqg run-generation --language english --models <model-name> \
    --run-id smoke --output-dir outputs --env-path ../../.env
uv run rcqg extract-pairs --run-id smoke --output-dir outputs
```

A good result is `ok=1` for the model in the last command's output, with a pair count
inside the range for the text's grade (see the table above); open
`outputs/smoke/pairs.jsonl` to read the pairs. A `count_mismatch` or parse status is
reported, not an error.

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

`judge-pairs` judges each pair with the specified pair rubric and each response's whole
set with the specified set rubric. Both rubrics live in [`rubrics/vX.X/`](rubrics/v0.3/)
alongside the raw Excel source they were transcribed from. Responses with no extracted
pairs are not sent to the judge. Passages come from the items file recorded in the run's
`config.json`; use `--items-path` to point elsewhere. The default rubrics can be
overridden with `--pair-rubric-path` and `--set-rubric-path` (for trying a non-default
rubric without editing the committed files).

Each judge model writes to its own folder. A rerun reuses any stored call whose judge
prompt and model are unchanged, so editing a rubric re-judges only what it affects. An
interrupted run picks up where it stopped.

### Per-item placeholders

The rubrics carry `{grade}`, `{min_pairs}`, `{max_pairs}`, and `{skill_mix}` tokens that
the plan step resolves per benchmark item. The values come from `prompts.PAIR_RANGES`
and `prompts.JUDGE_SKILL_MIX` — the same per-grade tables that drive the generation
prompt (via `SKILL_MIX`). One source module; the rubric cannot drift from the prompt.
`JUDGE_SKILL_MIX` holds the judge-facing description ("what to check for"); `SKILL_MIX`
holds the model-facing imperative ("what to produce"). Both have the same grade keys,
enforced by an in-module assertion.

### Per-criterion views (`--judge-sees`)

Pass `--judge-sees` to `rcqg judge-pairs` to narrow what each pair criterion sees.
Instead of every criterion receiving the full `{passage, question, answers}` bundle,
each criterion receives only the slice its `PAIR_VIEWS` entry declares (mirroring the
"Judge Sees" column of the v0.3.2 raw rubric spreadsheet).

The motivation is that the model's provided `answers` are part of what's being
evaluated, not ground truth. For criteria that assess question quality (e.g.
`G2_question_guessable`, `I3_one_answer`, `I7_useful`), showing the judge the model's
answer biases its reasoning; the right procedure is to read the passage, read the
question, derive the correct answer, and then judge. Withholding the model's answer
forces that path.

```bash
uv run rcqg judge-pairs --run-id my-run --output-dir outputs \
    --judge-model <judge-model> --env-path ../../.env --judge-sees
```

Default is off; passing `--judge-sees` turns it on (explicit `--no-judge-sees` for
clarity in scripts). Output lands in the same `judgments/<judge-model>/` folder either
way; `judge_summary.json` records the active state and the resolved view per criterion
under `view_config`, so a reader of the summary can audit exactly what the judge was
shown. Rerunning the same run with and without the flag will overwrite the previous
outputs — use `--run-id` to keep both.

The view mapping lives in `PAIR_VIEWS` in `judging/plans.py`; adding a new view
combination requires adding an entry to `_PAIR_SUBJECTS` (so the "You are evaluating
{subject}" sentence accurately reflects what the prompt actually shows). An import-time
assertion rejects `PAIR_VIEWS` entries that reference an unsupported combination.

### Scoring

`judge_summary.json` scores each benchmark item (one response) on a 0–100 scale.

```text
item score = 0.5 × sum(pair scores) / max(min_pairs, extracted) + 0.5 × set score
```

`min_pairs` is the floor of the pair-count range the model was asked for (from the items
file, by grade). Dividing by `max(min_pairs, extracted)` penalises a model that produces
fewer pairs than the floor: each missing pair counts as 0 against the denominator.
Overproducing above the floor is not penalised — the divisor just grows with
`extracted`.

The **set score** is itself a weighted blend: the LLM-judged `QuestionAnswerSetRubric`
section (weight 1.0) plus a deterministic `MechanicalChecks:PairCount` section (weight
0.5) that scores 100 when `extracted ∈ [min_pairs, max_pairs]` else 0. S1 (pair count in
range) is implemented this way instead of as an LLM criterion, so the rubric doesn't pay
an LLM call to answer a count comparison and the pair-score divisor doesn't double-count
the same constraint. The weight is a module constant in `judging/checks.py`; see
`PAIR_COUNT_WEIGHT`.

> [!NOTE] The 0.5/0.5 pair/set weights are placeholders and `PAIR_COUNT_WEIGHT` is
> likely to be tuned after we see more judge runs.

- `parse_failed` and `no_pairs` items score 0.
- `call_error` items (the generation call failed), `no_pair_range` items (the item has
  no pair range because it is missing from the items file or has an unsupported grade),
  items with no passage, and items with a failed judgment are unscored. They are counted
  under `benchmark_items_unscored_by_reason`.
- `benchmark_score` is the mean over scored items for now. It is `null` when no item is
  scored.

## Results layout after extraction and judging

```text
outputs/<run-id>/
├── config.json, log.json
├── responses/responses_<model>.jsonl          raw output, one row per text
├── pairs.jsonl                                one row per extracted pair
├── response_status.jsonl                      one row per response, with parse_status
├── extraction_summary.json
└── judgments/<judge-model>/
    ├── pair_judgments.jsonl
    ├── set_judgments.jsonl
    ├── judge_calls.jsonl                      every successful judge call
    └── judge_summary.json                     per-model scores
```
