"""Inca yupana board model, decimal <-> yupana converter, and Tawa Pukllay moves.

Implements the 5-row x 4-column board and five simplification moves defined in
Dhavit Prem's modern pedagogical Tawa Pukllay method, as presented in:
    Grupo Alquerque (Sevilla), "Breve manual de la Yupana — Método 'Tawa Pukllay'
    de Dhavit Prem", XX Feria de la Ciencia, Sevilla
    (see docs/yupana_rules.md for full citations and rules).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Iterable, Mapping

# Place-value rows ordered top to bottom (DM, UM, C, D, U).
ROWS: tuple[int, ...] = (10000, 1000, 100, 10, 1)

# Column weights ordered left to right (C5, C3, C2, C1).
COLUMNS: tuple[int, ...] = (5, 3, 2, 1)

# Maximum value representable on the standard 5-row board.
MAX_VALUE: int = 99_999

# Supported ASCII table serialization formats.
SERIALIZATION_COUNTS: str = "ascii_table_counts"
SERIALIZATION_O: str = "ascii_table_o"
DEFAULT_SERIALIZATION: str = SERIALIZATION_COUNTS
VALID_SERIALIZATIONS: tuple[str, ...] = (
    SERIALIZATION_COUNTS,
    SERIALIZATION_O,
    "ascii_table",
)

# Fixed cell widths per serialization (independent of cell content).
_FIXED_COL_WIDTHS: dict[str, int] = {
    SERIALIZATION_COUNTS: 2,
    "ascii_table": 2,
    SERIALIZATION_O: 5,
}
_ROW_LABEL_WIDTH: int = 5  # len("10000")

# Unique minimum-seed, max-one-seed-per-cell encoding for each decimal digit 0..9.
CANONICAL_DIGITS: dict[int, frozenset[int]] = {
    0: frozenset(),
    1: frozenset({1}),
    2: frozenset({2}),
    3: frozenset({3}),
    4: frozenset({3, 1}),
    5: frozenset({5}),
    6: frozenset({5, 1}),
    7: frozenset({5, 2}),
    8: frozenset({5, 3}),
    9: frozenset({5, 3, 1}),
}

_CANONICAL_PATTERNS: frozenset[frozenset[int]] = frozenset(CANONICAL_DIGITS.values())
_ROW_TO_INDEX: dict[int, int] = {row: idx for idx, row in enumerate(ROWS)}
_COL_TO_INDEX: dict[int, int] = {col: idx for idx, col in enumerate(COLUMNS)}

_ASCII_INT_RE = re.compile(r"[0-9]+")
_STRICT_O_RE = re.compile(r"o+")
_LENIENT_SEED_RE = re.compile(r"[oO*●]+")


class YupanaOverflowError(ValueError):
    """Raised when a value or carry exceeds the 5-row board capacity (99,999)."""


@dataclass(frozen=True)
class MoveStep:
    """A single Tawa Pukllay simplification move applied to a row."""

    move: str
    row: int
    description: str


@dataclass(frozen=True)
class YupanaBoard:
    """Immutable 5x4 Inca yupana board state (rows 10000..1, columns 5,3,2,1).

    Each cell holds a non-negative integer count of seeds. Canonical boards have
    at most one seed per cell and match ``CANONICAL_DIGITS`` on every row.
    Stacked (unsimplified) boards may hold multiple seeds in a cell.
    """

    grid: tuple[tuple[int, int, int, int], ...]

    def __post_init__(self) -> None:
        if len(self.grid) != len(ROWS):
            raise ValueError(f"Expected {len(ROWS)} rows, got {len(self.grid)}")
        for r_idx, row_vals in enumerate(self.grid):
            if len(row_vals) != len(COLUMNS):
                raise ValueError(
                    f"Row {ROWS[r_idx]} expected {len(COLUMNS)} columns, got {len(row_vals)}"
                )
            for c_idx, count in enumerate(row_vals):
                if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                    raise ValueError(
                        f"Cell ({ROWS[r_idx]}, {COLUMNS[c_idx]}) count must be a non-negative int, "
                        f"got {count!r}"
                    )

    @classmethod
    def empty(cls) -> YupanaBoard:
        """Return an empty board representing 0."""
        return cls(tuple((0, 0, 0, 0) for _ in ROWS))

    @classmethod
    def from_cells(cls, cells: Mapping[tuple[int, int], int]) -> YupanaBoard:
        """Construct a board from a mapping of ``(row, col) -> seed_count``."""
        mutable = [[0, 0, 0, 0] for _ in ROWS]
        for (row, col), count in cells.items():
            if row not in _ROW_TO_INDEX:
                raise ValueError(f"Invalid row {row!r}; expected one of {ROWS}")
            if col not in _COL_TO_INDEX:
                raise ValueError(f"Invalid column {col!r}; expected one of {COLUMNS}")
            mutable[_ROW_TO_INDEX[row]][_COL_TO_INDEX[col]] = count
        return cls(tuple(tuple(r) for r in mutable))  # type: ignore[arg-type]

    @classmethod
    def from_int(cls, n: int) -> YupanaBoard:
        """Encode an integer ``0 <= n <= 99_999`` into its canonical board."""
        return decimal_to_yupana(n)

    @classmethod
    def from_ascii(
        cls,
        text: str,
        serialization: str = DEFAULT_SERIALIZATION,
        *,
        strict: bool = False,
    ) -> YupanaBoard:
        """Parse a serialized yupana board from text, honoring ``serialization``."""
        board, _mode = parse_ascii_table(text, serialization=serialization, strict=strict)
        return board

    def get(self, row: int, col: int) -> int:
        """Return the number of seeds in cell ``(row, col)``."""
        if row not in _ROW_TO_INDEX:
            raise ValueError(f"Invalid row {row!r}; expected one of {ROWS}")
        if col not in _COL_TO_INDEX:
            raise ValueError(f"Invalid column {col!r}; expected one of {COLUMNS}")
        return self.grid[_ROW_TO_INDEX[row]][_COL_TO_INDEX[col]]

    def row_counts(self, row: int) -> tuple[int, int, int, int]:
        """Return the ``(c5, c3, c2, c1)`` seed counts for ``row``."""
        if row not in _ROW_TO_INDEX:
            raise ValueError(f"Invalid row {row!r}; expected one of {ROWS}")
        return self.grid[_ROW_TO_INDEX[row]]

    def row_digit_value(self, row: int) -> int:
        """Return the column-weighted row sum ``5*c5 + 3*c3 + 2*c2 + 1*c1`` for ``row``."""
        c5, c3, c2, c1 = self.row_counts(row)
        return 5 * c5 + 3 * c3 + 2 * c2 + c1

    def to_int(self) -> int:
        """Decode the board to its decimal integer value (works for stacked boards too)."""
        return yupana_to_decimal(self)

    def total_seeds(self) -> int:
        """Return the total number of seeds on the board."""
        return sum(count for row_vals in self.grid for count in row_vals)

    def is_canonical(self) -> bool:
        """Return True iff every cell has <= 1 seed and every row is canonical."""
        for row_vals in self.grid:
            if any(count > 1 for count in row_vals):
                return False
            active = frozenset(
                col for col, count in zip(COLUMNS, row_vals) if count == 1
            )
            if active not in _CANONICAL_PATTERNS:
                return False
        return True

    def __add__(self, other: YupanaBoard) -> YupanaBoard:
        """Stack two boards by summing seed counts cell-by-cell (without simplifying)."""
        if not isinstance(other, YupanaBoard):
            return NotImplemented
        return stack_boards((self, other))

    def to_ascii(self, serialization: str = DEFAULT_SERIALIZATION) -> str:
        """Render the board as a fixed-width ASCII table.

        Column width depends only on ``serialization``, never on cell content.

        Args:
            serialization:
                - ``"ascii_table_counts"`` (default, also aliased as ``"ascii_table"``):
                  integer seed count per cell (``0``, ``1``, ``2``, ...), fixed width 2.
                - ``"ascii_table_o"``: ``.`` for 0 seeds, ``"o" * k`` for ``k >= 1`` seeds,
                  fixed width 5.
        """
        if serialization not in _FIXED_COL_WIDTHS:
            raise ValueError(f"Unsupported serialization: {serialization!r}")

        col_width = _FIXED_COL_WIDTHS[serialization]
        if serialization in (SERIALIZATION_COUNTS, "ascii_table"):
            cell_strs = [[str(count) for count in row_vals] for row_vals in self.grid]
            align_right = True
        else:
            cell_strs = [
                ["." if count == 0 else "o" * count for count in row_vals]
                for row_vals in self.grid
            ]
            align_right = False

        header_cells = [str(col).rjust(col_width) for col in COLUMNS]
        header = f"{'Row':<{_ROW_LABEL_WIDTH}} | " + " | ".join(header_cells)
        sep = (
            "-" * (_ROW_LABEL_WIDTH + 1)
            + "+"
            + "+".join("-" * (col_width + 2) for _ in COLUMNS)
        )

        lines = [header, sep]
        for r_idx, row in enumerate(ROWS):
            if align_right:
                formatted_cells = [cell.rjust(col_width) for cell in cell_strs[r_idx]]
            else:
                formatted_cells = [cell.ljust(col_width) for cell in cell_strs[r_idx]]
            lines.append(
                f"{row:>{_ROW_LABEL_WIDTH}} | " + " | ".join(formatted_cells)
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_ascii()


def decimal_to_yupana(n: int) -> YupanaBoard:
    """Convert an integer ``0 <= n <= 99_999`` to its canonical yupana board."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"Expected int, got {type(n).__name__}")
    if n < 0:
        raise ValueError(f"Yupana board cannot represent negative numbers: {n}")
    if n > MAX_VALUE:
        raise YupanaOverflowError(
            f"Value {n} exceeds maximum representable value {MAX_VALUE}"
        )

    rows_grid: list[tuple[int, int, int, int]] = []
    for row in ROWS:
        digit = (n // row) % 10
        active = CANONICAL_DIGITS[digit]
        rows_grid.append(tuple(1 if col in active else 0 for col in COLUMNS))  # type: ignore[arg-type]
    return YupanaBoard(tuple(rows_grid))


def yupana_to_decimal(board: YupanaBoard) -> int:
    """Decode any (canonical or stacked) yupana board to its integer value."""
    total = 0
    for row, row_vals in zip(ROWS, board.grid):
        row_sum = 0
        for col, count in zip(COLUMNS, row_vals):
            row_sum += col * count
        total += row * row_sum
    return total


def stack_boards(boards: Iterable[YupanaBoard]) -> YupanaBoard:
    """Superimpose multiple boards by summing seed counts cell-by-cell."""
    acc = [[0, 0, 0, 0] for _ in ROWS]
    for board in boards:
        for r_idx in range(len(ROWS)):
            for c_idx in range(len(COLUMNS)):
                acc[r_idx][c_idx] += board.grid[r_idx][c_idx]
    return YupanaBoard(tuple(tuple(r) for r in acc))  # type: ignore[arg-type]


def simplify_with_trace(board: YupanaBoard) -> tuple[YupanaBoard, list[MoveStep]]:
    """Simplify a stacked yupana board to canonical form using Tawa Pukllay moves.

    Processes rows from bottom (1) to top (10000), applying the five basic moves
    (kikin, iskay, kimsa, pichana, pisqa) until no move applies.

    Returns:
        A tuple ``(canonical_board, trace)`` where ``trace`` lists each applied move.

    Raises:
        YupanaOverflowError: If a ``pisqa`` carry occurs on row 10000 (sum > 99,999).
    """
    # Mutable copy indexed by r_idx (0=10000 .. 4=1) and c_idx (0=C5, 1=C3, 2=C2, 3=C1).
    grid = [list(row_vals) for row_vals in board.grid]
    trace: list[MoveStep] = []

    # Work from bottom row (units, index 4) to top row (10000, index 0).
    for r_idx in range(len(ROWS) - 1, -1, -1):
        row_val = ROWS[r_idx]
        row = grid[r_idx]

        while True:
            # Right-to-left within the row: C1 (idx 3) -> C2 (idx 2) -> C3 (idx 1) -> C5 (idx 0).
            # 1. Kikin (equivalents in C1): 5x1->5, 3x1->3, 2x1->2
            if row[3] >= 5:
                row[3] -= 5
                row[0] += 1
                trace.append(MoveStep("kikin-5", row_val, "5x1 -> 5"))
                continue
            if row[3] >= 3:
                row[3] -= 3
                row[1] += 1
                trace.append(MoveStep("kikin-3", row_val, "3x1 -> 3"))
                continue
            if row[3] >= 2:
                row[3] -= 2
                row[2] += 1
                trace.append(MoveStep("kikin-2", row_val, "2x1 -> 2"))
                continue

            # 2. Iskay (short open in C2): 2x2 -> 3 + 1
            if row[2] >= 2:
                row[2] -= 2
                row[1] += 1
                row[3] += 1
                trace.append(MoveStep("iskay", row_val, "2x2 -> 3+1"))
                continue

            # 3. Pichana 1-2: 1 + 2 -> 3
            if row[3] >= 1 and row[2] >= 1:
                row[3] -= 1
                row[2] -= 1
                row[1] += 1
                trace.append(MoveStep("pichana-1-2", row_val, "1+2 -> 3"))
                continue

            # 4. Kimsa (long open in C3): 2x3 -> 5 + 1
            if row[1] >= 2:
                row[1] -= 2
                row[0] += 1
                row[3] += 1
                trace.append(MoveStep("kimsa", row_val, "2x3 -> 5+1"))
                continue

            # 5. Pichana 2-3: 2 + 3 -> 5
            if row[2] >= 1 and row[1] >= 1:
                row[2] -= 1
                row[1] -= 1
                row[0] += 1
                trace.append(MoveStep("pichana-2-3", row_val, "2+3 -> 5"))
                continue

            # 6. Pisqa (carry from C5): 2x5 -> 1 seed in next higher row, C1
            if row[0] >= 2:
                if r_idx == 0:
                    raise YupanaOverflowError(
                        f"Carry out of row {ROWS[0]} exceeds maximum value {MAX_VALUE}"
                    )
                row[0] -= 2
                grid[r_idx - 1][3] += 1
                trace.append(
                    MoveStep("pisqa", row_val, f"2x5 -> carry 1 to row {ROWS[r_idx - 1]}")
                )
                continue

            break

    result = YupanaBoard(tuple(tuple(r) for r in grid))  # type: ignore[arg-type]
    return result, trace


def simplify(board: YupanaBoard) -> YupanaBoard:
    """Simplify a stacked yupana board to its unique canonical form."""
    result, _ = simplify_with_trace(board)
    return result


def _parse_cell_token_strict(token: str, serialization: str) -> int:
    """Parse a cell token strictly according to ``serialization``."""
    cleaned = token.strip()
    if serialization in (SERIALIZATION_COUNTS, "ascii_table"):
        if _ASCII_INT_RE.fullmatch(cleaned):
            return int(cleaned)
        raise ValueError(
            f"Strict {serialization} expected ASCII integer, got {token!r}"
        )
    if serialization == SERIALIZATION_O:
        if cleaned == ".":
            return 0
        if _STRICT_O_RE.fullmatch(cleaned):
            return len(cleaned)
        raise ValueError(
            f"Strict {serialization} expected '.' or 'o+', got {token!r}"
        )
    raise ValueError(f"Unsupported serialization: {serialization!r}")


def _parse_cell_token_lenient(token: str) -> int:
    """Parse a cell token leniently (ASCII integer, empty/'.'/'-', or seed glyphs)."""
    cleaned = token.strip()
    if cleaned in ("", ".", "-"):
        return 0
    if _ASCII_INT_RE.fullmatch(cleaned):
        return int(cleaned)
    if _LENIENT_SEED_RE.fullmatch(cleaned):
        return len(cleaned)
    raise ValueError(f"Unrecognized cell token: {token!r}")


def _parse_table_with_cell_parser(
    text: str, cell_parser: Callable[[str], int]
) -> YupanaBoard:
    """Extract all 5 rows of a pipe-delimited yupana ASCII table."""
    if not isinstance(text, str):
        raise ValueError(f"Expected str, got {type(text).__name__}")

    parsed_rows: dict[int, tuple[int, int, int, int]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("|"):
            line = line[1:]
        if line.endswith("|"):
            line = line[:-1]
        if "|" not in line:
            continue

        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 5:
            continue

        row_label = parts[0]
        if not _ASCII_INT_RE.fullmatch(row_label):
            # Header row (e.g. "Row | 5 | 3 | 2 | 1") or non-row text.
            continue
        row_val = int(row_label)
        if row_val not in _ROW_TO_INDEX:
            raise ValueError(f"Unexpected row label {row_val!r}; expected one of {ROWS}")
        if row_val in parsed_rows:
            raise ValueError(f"Duplicate row {row_val} in ASCII table")

        counts = tuple(cell_parser(tok) for tok in parts[1:])
        parsed_rows[row_val] = counts  # type: ignore[assignment]

    missing = [r for r in ROWS if r not in parsed_rows]
    if missing:
        raise ValueError(f"Incomplete yupana ASCII table; missing rows: {missing}")

    return YupanaBoard(tuple(parsed_rows[r] for r in ROWS))


def parse_ascii_table(
    text: str,
    serialization: str = DEFAULT_SERIALIZATION,
    *,
    strict: bool = False,
) -> tuple[YupanaBoard, str]:
    """Parse a yupana ASCII table, returning ``(board, mode)``.

    First attempts strict parsing matching ``serialization``. If ``strict`` is
    False and strict parsing fails, falls back to lenient parsing.

    Args:
        text: Text containing a 5-row pipe-delimited yupana table.
        serialization: Expected serialization (``"ascii_table_counts"`` or
            ``"ascii_table_o"``).
        strict: If True, disallow lenient fallback and raise ``ValueError`` if
            ``text`` does not strictly match ``serialization``.

    Returns:
        ``(board, mode)`` where ``mode`` is ``"strict"`` or ``"lenient"``.

    Raises:
        ValueError: If ``serialization`` is unknown or the table cannot be parsed.
    """
    if serialization not in VALID_SERIALIZATIONS:
        raise ValueError(f"Unsupported serialization: {serialization!r}")

    try:
        board = _parse_table_with_cell_parser(
            text, lambda tok: _parse_cell_token_strict(tok, serialization)
        )
        return board, "strict"
    except ValueError:
        if strict:
            raise

    board = _parse_table_with_cell_parser(text, _parse_cell_token_lenient)
    return board, "lenient"
