# Yupana Rules — Tawa Pukllay Method

This document defines the exact yupana board model, canonical digit encoding,
simplification moves, and text serialization used by **yupana-bench**.

## 1. Source & Scope

All rules in this repository follow the **Tawa Pukllay** modern pedagogical
method of **Dhavit Prem**, as presented in:

- **Pedagogical manual:** Grupo Alquerque (Sevilla),
  *Breve manual de la Yupana — Método "Tawa Pukllay" de Dhavit Prem*,
  XX Feria de la Ciencia, Sevilla (not redistributed in this repository due to
  third-party copyright).
- **Primary method cited in Section 5 of the manual:** Dhavit Prem,
  *Yupana Inka — Decodificando la Matemática Inka: Tawa Pukllay "Los 4 Juegos
  Sagrados de los Inkas"*.
- **Additional bibliography cited in Section 5 of the manual:**
  - Cultura Científica (2018), *Quipu y yupana, instrumentos matemáticos incas* (Parts I & II).
  - Saldívar (2019), *Tawa Pukllay* (Funes / Universidad de los Andes).
  - Apaza Luque, *Yupana* thesis (Universidad Autónoma de Madrid).
  - Zevallos Mamani, *Monografía sobre la Yupana* (Universidad Nacional de Educación, Perú).

> **Historical note:** Modern scholarship proposes multiple competing
> reconstructions of how the historical Inca yupana (famously illustrated by
> Felipe Guamán Poma de Ayala in 1615) was operated. **yupana-bench** does not
> claim Tawa Pukllay is the historical Inca calculation algorithm; it adopts
> this specific published modern pedagogical method so that every rule, move,
> and canonical state is unambiguous and verifiable.

---

## 2. Board Geometry & Cell Values

From Section 1 of the manual:

- The board is a **5 × 4 matrix** (20 cells):
  - **5 rows** (top to bottom), representing powers of 10:
    | Row value | Spanish label | Quechua name (manual) |
    |----------:|---------------|-----------------------|
    | `10000`   | DM (decenas de millar) | *hunu* |
    | `1000`    | UM (unidades de millar) | *waranqa* |
    | `100`     | C (centenas) | *pachaq* |
    | `10`      | D (decenas) | *chunka* |
    | `1`       | U (unidades) | *-yoq / -niyoq* |
  - **4 columns** (left to right), with weights **`5, 3, 2, 1`** (`C5, C3, C2, C1`).
- Each seed placed in cell `(row r, col c)` contributes **`r × c`** to the board's
  total value. The dots printed inside each cell on the physical board are
  reference indicators for that cell's column weight (`5, 3, 2, 1`).
- For any board state (canonical or stacked), the decimal value is:
  $$\text{value}(B) = \sum_{r \in \{10000,1000,100,10,1\}} \sum_{c \in \{5,3,2,1\}} B[r, c] \cdot r \cdot c$$
  where $B[r, c] \in \mathbb{Z}_{\ge 0}$ is the number of seeds in cell `(r, c)`.

---

## 3. Canonical Encoding & Maximum Value

From Section 2 of the manual, a number is written in **canonical (simplified)
form** by placing the **fewest seeds per row** with **at most one seed per
cell**. This yields a unique encoding for every decimal digit `0..9`:

| Digit | Active columns | Seeds |
|------:|----------------|------:|
| `0`   | `{}`           | 0     |
| `1`   | `{1}`          | 1     |
| `2`   | `{2}`          | 1     |
| `3`   | `{3}`          | 1     |
| `4`   | `{3, 1}`       | 2     |
| `5`   | `{5}`          | 1     |
| `6`   | `{5, 1}`       | 2     |
| `7`   | `{5, 2}`       | 2     |
| `8`   | `{5, 3}`       | 2     |
| `9`   | `{5, 3, 1}`    | 3     |

### Value range and overflow policy

- On the standard 5-row board (`10000 .. 1`), the maximum canonically
  representable integer is **`99,999`** (`MAX_VALUE = 99_999`).
- In **yupana-bench**, all addition problems are capped so that
  `sum(addends) <= 99,999`. Encoding a value `> 99,999` or triggering a carry
  out of row `10000` raises `YupanaOverflowError`.
- **Natural extension (not enabled in v0.1):** Adding higher power-of-10 rows
  `10^5, 10^6, ...` above `10000` extends the board to `10^k - 1` without
  changing any rule or move.

---

## 4. Simplification Moves (Addition)

To add numbers on the yupana (Section 4.1 of the manual):

1. **Stack** the canonical boards of all addends onto a single board (summing
   seed counts cell-by-cell).
2. **Simplify** from bottom (`1`) to top (`10000`), right to left (`C1 → C5`),
   applying the five basic Tawa Pukllay moves (Section 3) until no move applies:

| Move | Manual name | Condition (in row `r`) | Effect |
|------|-------------|------------------------|--------|
| **`iskay`** | *Abrir corto* (3.1) | 2 seeds in `C2` | Remove 2 from `C2`; add 1 to `C3` and 1 to `C1` (`2×2 → 3+1`) |
| **`kimsa`** | *Abrir largo* (3.2) | 2 seeds in `C3` | Remove 2 from `C3`; add 1 to `C5` and 1 to `C1` (`2×3 → 5+1`) |
| **`pisqa`** | *Una ficha nace...* (3.3) | 2 seeds in `C5` | Remove 2 from `C5`; add 1 to `C1` of row `10×r` (`2×5 → 10`) |
| **`kikin`** | *Los equivalentes* (3.4) | 5, 3, or 2 seeds in `C1` | `5×1 → 5` (`kikin-5`), `3×1 → 3` (`kikin-3`), or `2×1 → 2` (`kikin-2`) |
| **`pichana`** | *Simplificación* (3.5) | `C1` & `C2` occupied, or `C2` & `C3` occupied | `1+2 → 3` (`pichana-1-2`), or `2+3 → 5` (`pichana-2-3`) |

### Termination and uniqueness

- Every move preserves the board's total decimal value.
- `kikin`, `pichana`, and `pisqa` strictly decrease the total seed count; `iskay`
  and `kimsa` preserve seed count while strictly increasing $\sum c^2$ within the
  row. Therefore simplification always terminates.
- A row has no applicable move iff every cell has `<= 1` seed and neither
  `{1, 2}` nor `{2, 3}` are simultaneously occupied. Exactly 10 subsets of
  `{5, 3, 2, 1}` satisfy this condition—precisely the 10 canonical digit
  encodings above.

### Worked examples from the manual (Section 4.1)

1. **`546 + 433 = 979`** (pp. 4–5; note that p. 5 contains a printed typo
   `"346 + 433 = 979"` in the final caption, while the problem statement on p. 4
   and all board photographs show `546 + 433 = 979`).
   Moves on row `10`: `kimsa` (`2×3 → 5+1`), `kikin-2` (`2×1 → 2`).
2. **`3781 + 428 = 4209`** (pp. 5–6).
   Moves: row `10`: `pichana-2-3`, `pisqa`; row `100`: `kikin-2`, `iskay`,
   `kimsa`, `kikin-2`, `pisqa`.

---

## 5. Text Serialization (`ascii_table_counts` and `ascii_table_o`)

Boards are rendered as 5-row pipe-delimited ASCII tables. Two serialization
modes are supported (recorded in the dataset's `serialization` field):

- **`ascii_table_counts` (default):** integer seed count per cell (`0`, `1`,
  `2`, ...). Works uniformly for both canonical and stacked unsimplified boards.
- **`ascii_table_o` (alternative):** `.` for empty cells (`0` seeds) and `o`
  repeated `k` times for `k >= 1` seeds (`o`, `oo`, `ooo`, ...).

Example (canonical `3781`, `ascii_table_counts`):

```text
Row   | 5 | 3 | 2 | 1
------+---+---+---+---
10000 | 0 | 0 | 0 | 0
 1000 | 0 | 1 | 0 | 0
  100 | 1 | 0 | 1 | 0
   10 | 1 | 1 | 0 | 0
    1 | 0 | 0 | 0 | 1
```

Example (stacked `546 + 433` before simplification, `ascii_table_counts`):

```text
Row   | 5 | 3 | 2 | 1
------+---+---+---+---
10000 | 0 | 0 | 0 | 0
 1000 | 0 | 0 | 0 | 0
  100 | 1 | 1 | 0 | 1
   10 | 0 | 2 | 0 | 1
    1 | 1 | 1 | 0 | 1
```

Same stacked board in `ascii_table_o`:

```text
Row   | 5 | 3  | 2 | 1
------+---+----+---+---
10000 | . | .  | . | .
 1000 | . | .  | . | .
  100 | o | o  | . | o
   10 | . | oo | . | o
    1 | o | o  | . | o
```
