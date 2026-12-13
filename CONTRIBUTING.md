# Contributing & Submitting Models to yupana-bench

We welcome community model evaluations and code improvements under the
**Apache License 2.0** (code) and **CC BY 4.0** (dataset).

## Submitting a Model Evaluation

### 1. Generate or verify the public test split (`v0.1.0`, `seed=42`)

```bash
python -m pip install -e ".[dev]"
python -m yupana_bench.generate --output-dir data --seed 42
```

Confirm `data/manifest.json` matches the published `v0.1.0` SHA-256 checksums.
Never include `private_test.jsonl` or `manifest_private.json` in a submission.

### 2. Run a dry-run cost check first

```bash
python -m yupana_bench.evaluate \
  --dataset data/test.jsonl \
  --model openai:<model-id>:2048 \
  --dry-run
```

### 3. Evaluate on the full 900-row public test split

```bash
python -m yupana_bench.evaluate \
  --dataset data/test.jsonl \
  --model openai:<model-id>:2048 \
  --workers 8 \
  --output results/submission_results.json
```

Notes:
- For reasoning models, pass `reasoning_effort` (`low`, `medium`, `high`) in a
  `--models-config` JSON file and set an adequate `max_tokens` (e.g. `4096`–`8192`)
  to avoid truncation.
- For variance estimation across repeated runs, add `--repeats 3`.

### 4. Verify your submission locally

```bash
python -m yupana_bench.verify_submission \
  --results results/submission_results.json \
  --dataset data/test.jsonl \
  --sample-size 20
```

Record the printed `sha256` of `results.json`.

### 5. Open a Pull Request or Issue

- Open a **Model Submission** issue using the `Submit a model evaluation`
  template (`.github/ISSUE_TEMPLATE/submit_model.yml`), OR
- Open a Pull Request adding your model's public aggregates and per-call
  predictions (with `raw_response` and `parsed_board`) under
  `leaderboard/v0.1/` (or the active version folder).
- Maintainers verify the SHA-256 checksum and spot-check a random sample of
  predictions before merging into the public Space.

## Required `results.json` Schema

Top-level fields:
- `dataset_version` (`"0.1.0"`)
- `split` (`"test"`)
- `total_examples` (`900`)
- `models`: list of model objects, each containing:
  - `name`, `provider`, `model_id`, `run_date_utc`
  - `effective_params` (`model`, `temperature`, `reasoning_effort`, `max_tokens`)
  - `truncation_count`, `api_error_count`, `finish_reason_counts`, `token_totals`
  - `overall` (macro-average across tasks + 10,000-resample cluster-bootstrap 95% CI)
  - `by_task`, `by_difficulty`, `by_carries_bin`, `yupana_simplify_taxonomy`, `paired_yupana_vs_decimal`
