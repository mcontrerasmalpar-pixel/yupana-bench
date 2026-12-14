# Changelog

All notable changes to **yupana-bench** are documented in this file.

## [0.2.0] — 2026-12-13

### Added
- **5-model public leaderboard ([`leaderboard/v0.2/`](leaderboard/v0.2/)):**
  added `openai/gpt-oss-120b` (open-weights 120B), `google/gemini-3.6-flash`,
  and `google/gemini-3.5-flash-lite`, plus fresh `yupana_simplify` runs with
  full `raw_response` and cell-by-cell `parsed_board` grids for all 5 models.
- **Controlled `v0.2.0` analyses:** `reasoning_effort` sweep (`low`/`medium`/`high`
  lifting `gpt-5.4-nano` `yupana_simplify` from `25.3%` to `90.0%`), public vs.
  `private_test` zero-contamination verification, `ascii_table_o` vs.
  `ascii_table_counts` format sensitivity, stochastic safety-filter retry check
  (`8/9` unblocked), and per-row error analysis (`10` & `100` carry rows).
- **Reasoning effort support (`models.py`):** `ModelConfig.reasoning_effort`
  (`low` / `medium` / `high`) with automatic HTTP 400 fallback and logging in
  `effective_params`.
- **Multi-run variance (`evaluate.py`):** `--repeats K` flag reporting
  mean ± std across repeated runs (`repeats_summary`).
- **Per-row & per-carry-column error analysis (`evaluate.py`):**
  `error_analysis.by_carry_column` (`1, 10, 100, 1000, 10000`) and
  `error_analysis.by_board_row` (`10000..1`) when `parsed_board` is recorded.
- **v0.2 dataset profile (`generate.py --dataset-profile v0.2`):** adds inverse
  task `decimal_to_yupana` and unbiased `hard_uniform` (`4x3`, `[1000, 9999]^3`)
  while keeping `v0.1` (`seed=42`) frozen and byte-identical.
- **Open leaderboard tooling:** `verify_submission.py` (SHA-256 + schema +
  random sample verification), `CONTRIBUTING.md`, GitHub Issue/PR templates.

### Changed
- **Static Space ([`space/index.html`](space/index.html)):** removed `#` rank
  column (alphabetical order by `model_id`, coherent with *"not a model
  ranking"*), surfaced `completed_accuracy` alongside headline accuracy, and
  tightened table layout at `1280px`.
- **Dataset card ([`DATASET_CARD.md`](DATASET_CARD.md)):** clarified base
  `seed=42` (`train seed=42`, `test seed=43`).

---

## [0.1.0] — 2026-12-13

- Initial public release of **yupana-bench** (`v0.1.0`, Tawa Pukllay modern
  pedagogical method, 5×4 board capped at `99,999`).
- Public dataset published at https://huggingface.co/datasets/makitty/yupana-bench
  (`450` train / `900` test, `CC BY 4.0`, per-row canary GUID).
- Replay-first Static Space published at
  https://huggingface.co/spaces/makitty/yupana-bench-leaderboard (`Apache 2.0`).
- Preliminary 2-model baseline archived in [`leaderboard/v0.1/`](leaderboard/v0.1/)
  (`google/gemini-3.1-flash-lite-preview`, `openai/gpt-5.4-nano-2026-03-17`).
