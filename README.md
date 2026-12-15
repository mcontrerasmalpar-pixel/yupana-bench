# yupana-bench

**Status:** `v0.2.1` (5 models evaluated across all 4 paired tasks — `decimal_to_decimal`, `yupana_to_decimal`, `yupana_simplify`, and the new step-by-step `yupana_moves` task — with interactive move-trace Replay, BFS shortest-path efficiency, `4096 → 8192` token-budget ablation, `reasoning_effort` sweep, format sensitivity, and `private_test` contamination check).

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

## Results (`v0.2.0`, public `data/test.jsonl`, `n = 900`, `max_tokens = 2048`)

Headline accuracy counts truncated and safety-filter-blocked calls as failures
(reported separately alongside **Completed Only**). Per-task slices report
**95% Wilson CIs** (primary); **Overall** is the macro-average across tasks with
a **10,000-resample cluster bootstrap 95% CI by `pair_id`**.

> **Note:** Models are listed alphabetically and differ in size, provider, and
> reasoning/truncation behavior; this table is **not** a model ranking.

| Model | `decimal_to_decimal` | `yupana_to_decimal` | `yupana_simplify` (Headline / Comp) | Overall Macro (95% Boot CI) | Completed Only | Trunc / Filter | Paired Gap (`Y − D`, McNemar `p`) | Tokens |
|---|---|---|---|---|---|---:|---:|---:|
| `google/gemini-3.1-flash-lite-preview` | **100.0%** | **98.0%** | **75.3%** / 75.8% | **91.1%** `[89.3, 92.8]` | **91.3%** | `2` / `0` | `-2.0 pp` (`0.031`) | `654,949` |
| `google/gemini-3.5-flash-lite` | **99.7%** | **99.3%** | **74.3%** / 88.1% | **91.1%** `[89.3, 92.8]` | **96.1%** | `47` / `0` | `-0.3 pp` (`1.000`) | `880,329` |
| `google/gemini-3.6-flash` | **100.0%** | **62.3%** (100% comp) | **6.7%** / 100.0% | **56.3%** `[54.1, 58.6]` | **100.0%** | `393` / `0` | `0.0 pp` (`1.000`) | `1,435,477` |
| `openai/gpt-5.4-nano-2026-03-17` | **98.7%** | **76.3%** | **25.3%** / 26.9% | **66.8%** `[64.2, 69.4]` | **68.1%** | `0` / `17` | `-22.3 pp` (`<1e-6`) | `534,626` |
| `openai/gpt-oss-120b` *(open-weights)* | **92.7%** | **98.0%** | **60.7%** / 94.3% | **83.8%** `[81.7, 85.9]` | **95.1%** | `107` / `0` | **`+5.3 pp`** (`0.0025`) | `1,058,847` |

### `yupana_moves` Results (`v0.2`, `data/v0.2/test.jsonl`, `n = 300` per model)

The 4th paired task (`yupana_moves`) requires models to output a legal sequence of Tawa Pukllay board moves (`iskay`, `kimsa`, `pisqa`, `kikin-2/3/5`, `pichana-1-2/2-3`) from the stacked board to canonical form, preventing the decimal-arithmetic shortcut possible on `yupana_simplify`.

| Model (`max_tokens`) | Solved (95% Wilson CI) | Easy / Med / Hard | Truncated | `illegal_rate` / move | Dominant Failure | L1 Progress | Steps vs BFS Shortest |
|---|---:|---:|---:|---:|---|---:|---:|
| `google/gemini-3.1-flash-lite-preview` (`4096`) | **19.7%** `[15.6, 24.5]` | 49% / 10% / 0% | `0` | `15.72%` | `precondition_failed` (`193`) | `0.402` | `+0.36` (`1.07×`) |
| `google/gemini-3.5-flash-lite` (`4096`) | **13.0%** `[9.7, 17.3]` | 34% / 3% / 2% | `0` | `32.89%` | `precondition_failed` (`247`) | `0.253` | `+0.41` (`1.08×`) |
| `google/gemini-3.6-flash` (`8192`*) | **95.3%** `[92.3, 97.2]` | 100% / 96% / 90% | `1` | **`0.037%`** | `stopped_early` (`12`) | `0.987` | `+1.23` (`1.15×`) |
| `openai/gpt-5.4-nano-2026-03-17` (`4096`) | **1.7%** `[0.7, 3.8]` | 5% / 0% / 0% | `1` | `69.34%` | `precondition_failed` (`294`) | `0.056` | `+0.00` (`1.00×`) |
| `openai/gpt-oss-120b` (`8192`*) | **56.0%** `[50.3, 61.5]` | 84% / 57% / 27% | `21` | **`0.45%`** | `stopped_early` (`101`) | `0.750` | `+1.29` (`1.17×`) |

*\*Token-budget ablation:* At `max_tokens=4096`, `gemini-3.6-flash` solved `180/300` (`60.0%`, `117` truncated; `98.4%` on completed) and `gpt-oss-120b` solved `113/300` (`37.7%`, `118` truncated; `62.1%` on completed). Retrying only the truncated calls at `max_tokens=8192` lifted them to **95.3%** and **56.0%**, respectively. Non-reasoning models had `0–1` truncations and failed on board-state tracking and move preconditions.

### Key `v0.2.0` Controlled Findings

- **`reasoning_effort` sweep (`openai/gpt-5.4-nano-2026-03-17`, `--limit 20`, `max_tokens=4096`):**
  Enabling `reasoning_effort` lifted `yupana_simplify` from **25.3%** (`default`) to
  **86.7%** (`low`), **88.3%** (`medium`), and **90.0%** (`high`), raising overall
  macro accuracy from **66.8% → 94.4%** and eliminating all content-filter false
  positives (`0/540` calls).
- **Contamination check (`public` vs `private_test`, `--limit 30`):**
  `google/gemini-3.1-flash-lite-preview`: `91.1%` public vs `91.9%` private (`+0.7 pp`);
  `openai/gpt-5.4-nano-2026-03-17`: `66.8%` public vs `64.1%` private (`-2.7 pp`).
  95% CIs overlap completely — no evidence of contamination.
- **Format sensitivity (`ascii_table_o` vs `ascii_table_counts`, `--limit 30`):**
  `gemini-3.1-flash-lite-preview` improved on `yupana_simplify` (`75.3% → 80.0%`),
  while `gpt-5.4-nano` shifted `+3.7 pp` on `yupana_to_decimal` (`76.3% → 80.0%`)
  and `-4.2 pp` on `yupana_simplify` (`25.3% → 21.1%`).
- **Per-row error pattern (`error_analysis.by_board_row`):** Across all models
  making errors, middle carry rows **`10` and `100`** consistently show the lowest
  row-level accuracy.
- **Stochastic safety filter:** Retrying the 9 originally blocked `gpt-5.4-nano`
  `yupana_simplify` prompts unblocked **8/9** on a single retry (`1/9` remained
  blocked), confirming non-deterministic safety-filter false positives.

Full `v0.2` aggregates and public per-call predictions (with `raw_response` and
cell-level `parsed_board` grids) live in [`leaderboard/v0.2/`](leaderboard/v0.2/);
archived `v0.1` results remain in [`leaderboard/v0.1/`](leaderboard/v0.1/).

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
  version   = {0.2.0},
  url       = {https://huggingface.co/datasets/makitty/yupana-bench},
  note      = {Code licensed under Apache-2.0; dataset licensed under CC-BY-4.0}
}
```

## Licenses

- **Code:** Apache License 2.0 ([`LICENSE`](LICENSE))
- **Datasets:** Creative Commons Attribution 4.0 International ([`DATASET_LICENSE`](DATASET_LICENSE))
