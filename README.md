# yupana-bench

**Status:** `v0.1` preliminary (2 baseline models evaluated on the 900-row public test split).

- **GitHub Repository:** https://github.com/mcontrerasmalpar-pixel/yupana-bench
- **Hugging Face Dataset (CC BY 4.0):** https://huggingface.co/datasets/makitty/yupana-bench
- **Hugging Face Leaderboard Space (Static):** https://huggingface.co/spaces/makitty/yupana-bench-leaderboard

An open, reproducible benchmark comparing LLM addition performance in standard
decimal notation versus 5×4 Inca yupana board states (**Tawa Pukllay** modern
pedagogical method, Dhavit Prem).

## Features

- **Formal Tawa Pukllay yupana engine** ([`yupana.py`](src/yupana_bench/yupana.py)):
  5×4 board (`10000..1` × `5,3,2,1`), canonical encodings for `0..99,999`, all
  5 simplification moves (`iskay`, `kimsa`, `pisqa`, `kikin`, `pichana`), and
  fixed-width ASCII table serialization (`ascii_table_counts` default,
  `ascii_table_o` alternative) with strict/lenient parsing.
- **Seeded paired dataset generator** ([`generate.py`](src/yupana_bench/generate.py)):
  Deterministic UTF-8 JSONL across 3 difficulties (`2x2`, `3x3`, `5x3` capped at
  `99,999`) and 3 paired tasks (`yupana_to_decimal`, `yupana_simplify`,
  `decimal_to_decimal`) sharing `pair_id`, with `carries`, `carry_sum`,
  per-row benchmark canary, permutation deduplication, and private test seed
  isolation.
- **Zero-dependency evaluation harness** ([`evaluate.py`](src/yupana_bench/evaluate.py),
  [`models.py`](src/yupana_bench/models.py)):
  OpenAI-compatible (configurable `base_url`) + Anthropic adapters, automatic
  `temperature` / `max_completion_tokens` fallback, retries, truncation and
  content-filter tracking (`finish_reason`), per-task 95% Wilson CIs,
  10,000-resample cluster-bootstrap overall CI by `pair_id`, carry-bin slices
  (`0-1`, `2`, `3`, `4+`), paired McNemar analysis, `--limit`, `--dry-run`,
  `--private-dataset`, and a zero-cost `MockModel`.
- **Leaderboard & Kaggle baseline**:
  Static Hugging Face Space ([`space/index.html`](space/index.html) hosted at
  https://huggingface.co/spaces/makitty/yupana-bench-leaderboard) and local
  Gradio app ([`app.py`](app.py)) reading versioned public aggregates in
  [`leaderboard/v0.1/results.json`](leaderboard/v0.1/results.json), Hugging Face
  dataset card ([`DATASET_CARD.md`](DATASET_CARD.md)), and a Kaggle baseline
  notebook ([`notebooks/kaggle_baseline.ipynb`](notebooks/kaggle_baseline.ipynb) —
  validated for `nbformat` structure only; not yet executed on Kaggle).

## Preliminary Results (`v0.1`, public `data/test.jsonl`, `n = 900`)

Headline accuracy counts truncated and safety-filter-blocked calls as failures
(reported separately). Per-task slices report **95% Wilson CIs** (primary);
**Overall** is the macro-average across tasks with a **10,000-resample cluster
bootstrap 95% CI by `pair_id`**.

> **Note:** The two baseline models differ in size, provider, and reasoning
> configuration (`google/gemini-3.1-flash-lite-preview` is a preview model;
> `openai/gpt-5.4-nano-2026-03-17` ran with default reasoning effort and
> `max_tokens=2048` and had 9/300 `yupana_simplify` prompts blocked by OpenAI's
> content filter). These numbers are preliminary baselines, **not** a model
> ranking.

| Model | `decimal_to_decimal` (95% Wilson CI) | `yupana_to_decimal` (95% Wilson CI) | `yupana_simplify` (95% Wilson CI) | Overall Macro (95% Cluster Boot CI) | Paired Gap (`Y - D`, McNemar `p`) | Measured Tokens |
|---|---|---|---|---|---|---:|
| `google/gemini-3.1-flash-lite-preview` | **100.0%** `[98.7, 100.0]` | **98.0%** `[95.7, 99.1]` | **75.7%** `[70.5, 80.2]` | **91.2%** `[89.4, 92.9]` | `-2.0 pp` (`p = 0.031`) | `653,473` |
| `openai/gpt-5.4-nano-2026-03-17` | **98.7%** `[96.6, 99.5]` | **76.3%** `[71.2, 80.8]` | **28.3%** `[23.5, 33.7]` | **67.8%** `[65.2, 70.3]` | `-22.3 pp` (`p < 1e-6`) | `546,849` |

Measured cost on the full 900-row public test set is approximately
**0.55M–0.65M total tokens per model** (`~0.25M` input + `~0.29M–0.41M` output).
Excluding truncated and content-filter-blocked calls, completed-only accuracy
is **91.3%** (`821/899`, `75.9%` on `yupana_simplify`) for
`google/gemini-3.1-flash-lite-preview` and **68.5%** (`610/891`, `29.2%` on
`yupana_simplify`) for `openai/gpt-5.4-nano-2026-03-17`.
Full aggregates and public per-call predictions are stored in
[`leaderboard/v0.1/`](leaderboard/v0.1/).

## Installation

Requires Python 3.11+.

```bash
python -m pip install -e ".[dev]"
# Optional: for the Gradio Space leaderboard
python -m pip install -e ".[app]"
```

## Reproduce Results

### 1. Run the test suite

```bash
pytest -v
```

### 2. Regenerate the public dataset (seed 42)

```bash
python -m yupana_bench.generate --output-dir data --seed 42
```

This writes `data/train.jsonl` (450 rows), `data/test.jsonl` (900 rows), and
`data/manifest.json` with SHA-256 checksums and carries histograms. To also
generate a held-out private split without leaking the private seed into
`manifest.json` or stdout:

```bash
python -m yupana_bench.generate --output-dir data --seed 42 --private-test-seed <SECRET_INT>
```

### 3. Dry-run cost & token estimate (no API calls)

```bash
python -m yupana_bench.evaluate \
  --dataset data/test.jsonl \
  --model openai:<model-id>:2048 \
  --model anthropic:<model-id>:2048 \
  --dry-run
```

### 4. End-to-end test with `MockModel` (zero API cost)

```bash
python -m yupana_bench.evaluate \
  --dataset data/test.jsonl \
  --mock \
  --limit 30 \
  --output results/mock_results.json
```

### 5. Evaluate real models via API

Set `OPENAI_API_KEY` and/or `ANTHROPIC_API_KEY` in your environment, then run:

```bash
python -m yupana_bench.evaluate \
  --dataset data/test.jsonl \
  --model openai:<model-id>:2048 \
  --model anthropic:<model-id>:2048 \
  --output results/results.json
```

Or evaluate on both public `test.jsonl` and held-out `private_test.jsonl` side by side:

```bash
python -m yupana_bench.evaluate \
  --dataset data/test.jsonl \
  --private-dataset data/private_test.jsonl \
  --model openai:<model-id>:2048 \
  --output results/results.json \
  --private-output results/private_comparison.json
```

You can also adapt [`notebooks/kaggle_baseline.ipynb`](notebooks/kaggle_baseline.ipynb)
on Kaggle (validated for `nbformat` structure only; not yet executed on Kaggle).

### 6. Launch the Gradio leaderboard locally

```bash
python app.py
```

By default `app.py` reads `leaderboard/v0.1/results.json` and only falls back to
`results/mock_results.json` (with a visible `MOCK DATA` banner) if no published
results file is found.

## Documentation & Sources

- Formal rules and historical scope: [`docs/yupana_rules.md`](docs/yupana_rules.md)
- Dataset card: [`DATASET_CARD.md`](DATASET_CARD.md)
- Submitting a model evaluation: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Version history: [`CHANGELOG.md`](CHANGELOG.md)
- Benchmark canary string: `yupana-bench:canary:7f9a3e2c-4b81-4d6e-9c12-8a5e0f4b3d71`

## Citation

See [`CITATION.cff`](CITATION.cff) or use:

```bibtex
@dataset{contreras2026yupanabench,
  title     = {yupana-bench: Inca Yupana (Tawa Pukllay) LLM Addition Benchmark},
  author    = {Contreras, Maria},
  year      = {2026},
  version   = {0.1.0},
  url       = {https://huggingface.co/datasets/makitty/yupana-bench},
  note      = {Code licensed under Apache-2.0; dataset licensed under CC-BY-4.0}
}
```

## Licenses

- **Code:** Apache License 2.0 ([`LICENSE`](LICENSE))
- **Datasets:** Creative Commons Attribution 4.0 International ([`DATASET_LICENSE`](DATASET_LICENSE))
