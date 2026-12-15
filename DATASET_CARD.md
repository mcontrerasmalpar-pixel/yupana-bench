---
language:
- en
license: cc-by-4.0
pretty_name: yupana-bench
task_categories:
- question-answering
- text-generation
tags:
- math
- arithmetic
- benchmark
- yupana
- inca
- reasoning
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: test
    path: data/test.jsonl
- config_name: v0.2
  data_files:
  - split: train
    path: data/v0.2/train.jsonl
  - split: test
    path: data/v0.2/test.jsonl
---

# yupana-bench

- **GitHub Repository (Apache 2.0):** https://github.com/mcontrerasmalpar-pixel/yupana-bench
- **Hugging Face Dataset (CC BY 4.0):** https://huggingface.co/datasets/makitty/yupana-bench
- **Leaderboard Space (Static):** https://huggingface.co/spaces/makitty/yupana-bench-leaderboard

**yupana-bench** is an open, reproducible benchmark for measuring **representation
sensitivity** in LLM arithmetic by comparing identical multi-addend addition
problems in two representations:

1. **Standard decimal notation** (`decimal_to_decimal`, control task).
2. **5×4 Inca yupana board states** encoded with Dhavit Prem's **Tawa Pukllay**
   method (`yupana_to_decimal` primary task and `yupana_simplify` secondary
   task).

---

## Intended Use

- **Primary use:** Evaluating how accurately LLMs decode, add, and canonically
  simplify non-standard positional arithmetic representations compared to
  identical decimal sums (`pair_id` paired design).
- **Out-of-scope use:** Pretraining or fine-tuning models on the public `test`
  split, or treating Tawa Pukllay as a settled historical reconstruction of
  pre-Columbian Inca arithmetic.

---

## Methodological & Historical Note

- **Modern pedagogical convention, not a historical claim:** All yupana rules,
  canonical digit encodings, and simplification moves in `yupana-bench` follow
  the modern **Tawa Pukllay** pedagogical method of **Dhavit Prem**, as
  documented in:
  - Grupo Alquerque (Sevilla), *Breve manual de la Yupana — Método "Tawa
    Pukllay" de Dhavit Prem*, XX Feria de la Ciencia, Sevilla.
  - Dhavit Prem, *Yupana Inka — Decodificando la Matemática Inka: Tawa Pukllay
    "Los 4 Juegos Sagrados de los Inkas"*.
- Modern scholarship proposes multiple competing reconstructions of how the
  historical Inca yupana (illustrated by Felipe Guamán Poma de Ayala in 1615)
  was operated. **This dataset makes no claim that Tawa Pukllay is the
  historical Inca algorithm**; it adopts a single published, unambiguous rule
  system so every board state has a unique canonical representation and
  deterministic verification.

---

## Board Specification & Value Cap

- **Board geometry:** 5 rows (`10000, 1000, 100, 10, 1`) × 4 columns
  (`5, 3, 2, 1`). A seed in cell `(row r, col c)` has value `r × c`.
- **Canonical digit encoding** (fewest seeds per row, max 1 seed per cell):
  `0:{}`, `1:{1}`, `2:{2}`, `3:{3}`, `4:{3,1}`, `5:{5}`, `6:{5,1}`,
  `7:{5,2}`, `8:{5,3}`, `9:{5,3,1}` — verified by brute force to be the unique
  minimum-seed one-per-cell representation for every integer in `0..99,999`.
- **Board cap (`99,999`):** The standard 5-row board represents integers up to
  **`99,999`**. All addition problems in v0.1.0 are capped at `sum(addends) <= 99,999`.
- **Default serialization (`ascii_table_counts`):** Fixed-width pipe-delimited
  ASCII table with integer seed counts (`0, 1, 2, ...`) per cell. An alternative
  repeated-`"o"` serialization (`ascii_table_o`) is supported by the generator.

---

## Dataset Structure

### Splits & Sizes (`v0.1.0` default & `v0.2.0` with `yupana_moves`, base `seed=42`: `train seed=42`, `test seed=43`)

| Config | Split | Rows | Per `(difficulty, task)` cell | File |
|---|---|---:|---:|---|
| `default` (`v0.1`, 3 tasks) | `train` | 450 | 50 | `data/train.jsonl` |
| `default` (`v0.1`, 3 tasks) | `test` | 900 | 100 | `data/test.jsonl` |
| `v0.2` (4 tasks, adds `yupana_moves`) | `train` | 600 | 50 | `data/v0.2/train.jsonl` |
| `v0.2` (4 tasks, adds `yupana_moves`) | `test` | 1,200 | 100 | `data/v0.2/test.jsonl` |

All `v0.1` task rows in `data/v0.2/` are byte-identical to `data/` apart from `dataset_version`. The 4th task, `yupana_moves`, shares the same `pair_id`s and stacked boards as `yupana_simplify`, requires outputting a legal sequence of Tawa Pukllay moves (`iskay`, `kimsa`, `pisqa`, `kikin-2/3/5`, `pichana-1-2/2-3`) ending in `DONE`, and includes one worked example from `train` (`train-easy-0000`).

A separate held-out `private_test` split is generated locally with an
unpublished random 64-bit seed and is **never** included in public releases.

### Paired Design & Deduplication

- Every underlying addition problem is assigned a `pair_id`
  (`{split}-{difficulty}-{idx:04d}`) and rendered across all **3 tasks** in the
  same split:
  - `yupana_to_decimal` (primary): canonical boards for each addend → decimal sum.
  - `yupana_simplify` (secondary): stacked unsimplified board → canonical board.
  - `decimal_to_decimal` (control): standard decimal expression → decimal sum.
- Problems are deduplicated by **sorted addend tuple** (`tuple(sorted(addends))`)
  within and across splits so permutations such as `(12, 34)` and `(34, 12)`
  never appear twice and zero addend multisets leak across splits.

### Difficulty Tiers & Hard-Tier Sampling Bias

| Difficulty | Spec (`digits x addends`) | Addend range | Sum cap |
|---|---|---|---|
| `easy` | `2x2` | `10..99` | `<= 198` |
| `medium` | `3x3` | `100..999` | `<= 2,997` |
| `hard` | `5x3` | `10,000..79,999` | `<= 99,999` |

> **Hard-tier sampling bias:** Requiring three 5-digit addends (`>= 10,000`) to
> sum `<= 99,999` restricts sampling via rejection sampling to the simplex
> `{a + b + c <= 99,999, a,b,c >= 10,000}`. Consequently, individual `hard`
> addends are bounded above by `79,999` and skewed toward lower leading digits
> compared to unconstrained uniform `[10,000, 99,999]^3`.

### Carries & Carries Bins

Each record includes both `carries` (number of base-10 columns producing a
carry `> 0`) and `carry_sum` (sum of carry magnitudes across columns).
Evaluations report accuracy across four carry bins: **`0-1`**, **`2`**, **`3`**,
and **`4+`**.

Public `test.jsonl` unique-problem carries distribution (100 problems per tier):

| Difficulty | `0` carries | `1` carry | `2` carries | `3` carries | `4` carries |
|---|---:|---:|---:|---:|---:|
| `easy` (`2x2`) | 22 | 43 | 35 | 0 | 0 |
| `medium` (`3x3`) | 1 | 10 | 33 | 56 | 0 |
| `hard` (`5x3`) | 1 | 3 | 13 | 42 | 41 |

### Schema

| Field | Type | Description |
|---|---|---|
| `id` | `string` | Unique row identifier (`{split}-{task}-{difficulty}-{idx:04d}`) |
| `pair_id` | `string` | Shared identifier across the 3 tasks for the same addends |
| `split` | `string` | `train` or `test` |
| `task` | `string` | `yupana_to_decimal`, `yupana_simplify`, or `decimal_to_decimal` |
| `representation` | `string` | `yupana` or `decimal` |
| `serialization` | `string` | `ascii_table_counts` (default), `ascii_table_o`, or `decimal` |
| `difficulty` | `string` | `easy`, `medium`, or `hard` |
| `difficulty_spec` | `string` | `2x2`, `3x3`, or `5x3` |
| `addends` | `list[int]` | Integer addends |
| `answer` | `int` | Exact sum (`sum(addends) <= 99,999`) |
| `carries` | `int` | Number of base-10 columns producing a carry (`> 0`) |
| `carry_sum` | `int` | Sum of carry magnitudes across all columns |
| `prompt` | `string` | English prompt ending with `Answer:` format instruction |
| `answer_board` | `string` (optional) | Canonical 5×4 ASCII table (present for `yupana_simplify`) |
| `dataset_version` | `string` | Dataset version (`0.1.0`) |
| `canary` | `string` | Benchmark canary GUID |
| `seed` | `int` | RNG seed used for this public split (`42` train, `43` test) |

---

## What the Gap Measures

- Because `yupana_to_decimal` and `decimal_to_decimal` are paired on identical
  sums (`pair_id`), the paired accuracy gap (`yupana_to_decimal - decimal_to_decimal`)
  measures **representation sensitivity**—specifically the **combined** cost of
  **decoding the 5×4 yupana board state and performing addition**, rather than
  isolating arithmetic from visual/structural parsing.
- `yupana_simplify` additionally tests multi-step state reduction and enforcing
  canonical minimum-seed encoding, allowing failure separation into parse
  failures, wrong numerical values, and right-value-but-non-canonical boards.

---

## Results (`v0.2.0`, public `test.jsonl`, `n = 900`, `max_tokens = 2048`)

> **Important caveat:** Models are listed alphabetically and differ in size,
> provider, reasoning configuration, and truncation behavior at `max_tokens=2048`;
> this table illustrates benchmark sensitivity and is **not** a model ranking.

| Model | `decimal_to_decimal` | `yupana_to_decimal` | `yupana_simplify` (Headline / Comp) | Overall Macro (95% Boot CI) | Completed Only | Trunc / Filter | Paired Gap (`Y − D`, McNemar `p`) |
|---|---|---|---|---|---|---:|---:|
| `google/gemini-3.1-flash-lite-preview` | **100.0%** | **98.0%** | **75.3%** / 75.8% | **91.1%** `[89.3, 92.8]` | **91.3%** | `2` / `0` | `-2.0 pp` (`0.031`) |
| `google/gemini-3.5-flash-lite` | **99.7%** | **99.3%** | **74.3%** / 88.1% | **91.1%** `[89.3, 92.8]` | **96.1%** | `47` / `0` | `-0.3 pp` (`1.000`) |
| `google/gemini-3.6-flash` | **100.0%** | **62.3%** (100% comp) | **6.7%** / 100.0% | **56.3%** `[54.1, 58.6]` | **100.0%** | `393` / `0` | `0.0 pp` (`1.000`) |
| `openai/gpt-5.4-nano-2026-03-17` | **98.7%** | **76.3%** | **25.3%** / 26.9% | **66.8%** `[64.2, 69.4]` | **68.1%** | `0` / `17` | `-22.3 pp` (`<1e-6`) |
| `openai/gpt-oss-120b` *(open-weights)* | **92.7%** | **98.0%** | **60.7%** / 94.3% | **83.8%** `[81.7, 85.9]` | **95.1%** | `107` / `0` | **`+5.3 pp`** (`0.0025`) |

- **`reasoning_effort` sweep (`openai/gpt-5.4-nano-2026-03-17`, `--limit 20`, `max_tokens=4096`):**
  `low`: **89.4%** macro (`86.7%` simplify) | `medium`: **92.8%** macro (`88.3%` simplify) | `high`: **94.4%** macro (`90.0%` simplify), with `0/540` content-filter blocks.
- **Public vs. `private_test` (`--limit 30`):** `gemini-3.1-flash-lite-preview` `91.1%` vs `91.9%` (`+0.7 pp`); `gpt-5.4-nano` `66.8%` vs `64.1%` (`-2.7 pp`) — overlapping 95% CIs, no evidence of contamination.
- **Format sensitivity (`ascii_table_o` vs `ascii_table_counts`, `--limit 30`):** `gemini-3.1-flash-lite-preview` `yupana_simplify` `75.3% → 80.0%`; `gpt-5.4-nano` `yupana_to_decimal` `76.3% → 80.0%`, `yupana_simplify` `25.3% → 21.1%`.

---

## Limitations

- **5-row cap (`99,999`):** Sums above `99,999` are excluded; multi-row
  extensions (`10^k`) are not evaluated in v0.1.0.
- **Single operation & convention:** v0.1.0 covers non-negative integer addition
  under Tawa Pukllay only (no subtraction, multiplication, or division).
- **Text serialization sensitivity:** Results depend on ASCII table tokenization
  and prompt wording; models may perform differently under alternative
  serializations (`ascii_table_o`, JSON, or image inputs).
- **Hard-tier simplex skew:** As noted above, `5x3` addends are skewed toward
  smaller leading digits due to the `99,999` cap.
- **Safety-filter false positives & baseline evaluation caveats:**
  - In our v0.1.0 baseline evaluation, `openai/gpt-5.4-nano` (`openai/gpt-5.4-nano-2026-03-17`)
    ran with default reasoning effort (`reasoning_effort` unset) and `max_tokens=2048`.
    `9/300` `yupana_simplify` prompts were blocked by OpenAI's content/usage-policy
    filter (HTTP 400) and are counted as failures in headline accuracy (reported
    separately as `content_filter`). On a single retry of those 9 blocked IDs,
    **8/9 succeeded** (`1/9` remained blocked), confirming the filter is
    stochastic; a fresh 300-row `yupana_simplify` re-run saw `17/300` blocks
    while enabling `reasoning_effort` eliminated all blocks (`0/540`).
  - `google/gemini-3.1-flash-lite` (`google/gemini-3.1-flash-lite-preview`) is a
    **preview model** whose weights and behavior may change prior to general
    availability.

---

## Benchmark Canary String

Please do **not** include this dataset or its prompts in model pretraining or
post-training corpora:

```text
yupana-bench:canary:7f9a3e2c-4b81-4d6e-9c12-8a5e0f4b3d71
```

---

## Reproduction

```bash
python -m yupana_bench.generate --output-dir data --seed 42
```

SHA-256 checksums and carries histograms are recorded in `data/manifest.json`.

---

## Citation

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

---

## Licenses

- **Dataset (`data/*.jsonl`, `data/manifest.json`):** [CC BY 4.0](DATASET_LICENSE)
- **Code (`src/`, `tests/`, `app.py`, notebooks):** [Apache License 2.0](LICENSE)
