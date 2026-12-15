"""Inca yupana board model, decimal <-> yupana converter, and Tawa Pukllay moves.

Implements the 5-row x 4-column board and five simplification moves defined in
Dhavit Prem's modern pedagogical Tawa Pukllay method, as presented in:
    Grupo Alquerque (Sevilla), "Breve manual de la Yupana — Método 'Tawa Pukllay'
    de Dhavit Prem", XX Feria de la Ciencia, Sevilla
    (see docs/yupana_rules.md for full citations and rules).
"""

from __future__ import annotations

import re
from collections import deque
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

# Supported Tawa Pukllay move names.
VALID_MOVES: tuple[str, ...] = (
    "iskay",
    "kimsa",
    "pisqa",
    "kikin-2",
    "kikin-3",
    "kikin-5",
    "pichana-1-2",
    "pichana-2-3",
)
_VALID_MOVE_SET: frozenset[str] = frozenset(VALID_MOVES)
_MOVE_SPEC_RE = re.compile(r"^\s*([a-z0-9-]+)\s*@\s*([0-9]+)\s*$", re.IGNORECASE)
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


def parse_move_spec(move_spec: str) -> tuple[str, int]:
    """Parse ``'move@row'`` (e.g. ``'kimsa@10'``) into ``(move_name, row_val)``."""
    if not isinstance(move_spec, str):
        raise ValueError(f"unparseable: expected str move, got {type(move_spec).__name__}")
    match = _MOVE_SPEC_RE.fullmatch(move_spec.strip())
    if not match:
        raise ValueError(f"unparseable: invalid move syntax {move_spec!r}; expected 'move@row'")
    move_name = match.group(1).lower()
    row_val = int(match.group(2))
    if move_name not in _VALID_MOVE_SET:
        raise ValueError(
            f"unparseable: unknown move {move_name!r}; expected one of {VALID_MOVES}"
        )
    if row_val not in _ROW_TO_INDEX:
        raise ValueError(
            f"unparseable: invalid row {row_val!r}; expected one of {ROWS}"
        )
    return move_name, row_val


def _board_changed_cells(
    before: YupanaBoard, after: YupanaBoard
) -> list[dict[str, int]]:
    """Return list of cells whose seed count changed between ``before`` and ``after``."""
    changed: list[dict[str, int]] = []
    for r_idx, row_val in enumerate(ROWS):
        for c_idx, col_val in enumerate(COLUMNS):
            b = before.grid[r_idx][c_idx]
            a = after.grid[r_idx][c_idx]
            if b != a:
                changed.append({"row": row_val, "col": col_val, "before": b, "after": a})
    return changed


def apply_move(
    board: YupanaBoard, move_spec: str
) -> tuple[YupanaBoard, list[dict[str, int]]]:
    """Apply a single Tawa Pukllay move ``'move@row'`` to ``board``.

    Returns:
        ``(new_board, changed_cells)`` where ``changed_cells`` lists every
        modified ``{row, col, before, after}`` cell.

    Raises:
        YupanaOverflowError: If ``pisqa@10000`` is applied (carry out of top row).
        ValueError: If ``move_spec`` is unparseable or its precondition fails.
    """
    move_name, row_val = parse_move_spec(move_spec)
    r_idx = _ROW_TO_INDEX[row_val]
    grid = [list(r) for r in board.grid]
    row = grid[r_idx]  # [C5, C3, C2, C1]

    if move_name == "iskay":
        if row[2] < 2:
            raise ValueError(
                f"precondition_failed: iskay@{row_val} requires >=2 seeds in C2, found {row[2]}"
            )
        row[2] -= 2
        row[1] += 1
        row[3] += 1
    elif move_name == "kimsa":
        if row[1] < 2:
            raise ValueError(
                f"precondition_failed: kimsa@{row_val} requires >=2 seeds in C3, found {row[1]}"
            )
        row[1] -= 2
        row[0] += 1
        row[3] += 1
    elif move_name == "pisqa":
        if row[0] < 2:
            raise ValueError(
                f"precondition_failed: pisqa@{row_val} requires >=2 seeds in C5, found {row[0]}"
            )
        if r_idx == 0:
            raise YupanaOverflowError(
                f"overflow: pisqa@{row_val} carries out of top row {ROWS[0]} (max {MAX_VALUE})"
            )
        row[0] -= 2
        grid[r_idx - 1][3] += 1
    elif move_name == "kikin-2":
        if row[3] < 2:
            raise ValueError(
                f"precondition_failed: kikin-2@{row_val} requires >=2 seeds in C1, found {row[3]}"
            )
        row[3] -= 2
        row[2] += 1
    elif move_name == "kikin-3":
        if row[3] < 3:
            raise ValueError(
                f"precondition_failed: kikin-3@{row_val} requires >=3 seeds in C1, found {row[3]}"
            )
        row[3] -= 3
        row[1] += 1
    elif move_name == "kikin-5":
        if row[3] < 5:
            raise ValueError(
                f"precondition_failed: kikin-5@{row_val} requires >=5 seeds in C1, found {row[3]}"
            )
        row[3] -= 5
        row[0] += 1
    elif move_name == "pichana-1-2":
        if row[3] < 1 or row[2] < 1:
            raise ValueError(
                f"precondition_failed: pichana-1-2@{row_val} requires >=1 in C1 and C2, "
                f"found C1={row[3]}, C2={row[2]}"
            )
        row[3] -= 1
        row[2] -= 1
        row[1] += 1
    elif move_name == "pichana-2-3":
        if row[2] < 1 or row[1] < 1:
            raise ValueError(
                f"precondition_failed: pichana-2-3@{row_val} requires >=1 in C2 and C3, "
                f"found C2={row[2]}, C3={row[1]}"
            )
        row[2] -= 1
        row[1] -= 1
        row[0] += 1

    new_board = YupanaBoard(tuple(tuple(r) for r in grid))  # type: ignore[arg-type]
    return new_board, _board_changed_cells(board, new_board)


def validate_trace(
    board: YupanaBoard,
    moves: Iterable[str],
    *,
    has_done: bool = True,
) -> dict[str, object]:
    """Validate a sequence of ``'move@row'`` strings starting from ``board``.

    Stops at the first illegal move. Ignores any moves emitted after ``board``
    becomes canonical, counting them in ``extra_moves``.

    Returns a dict with:
        ``solved``, ``clean_solved``, ``error_type``, ``first_error_step``,
        ``extra_moves``, ``missing_done``, ``num_legal_steps``, ``final_board``,
        and ``steps`` (list of ``{n, move, row, legal, board_after, changed_cells, error}``).
    """
    current = board
    steps: list[dict[str, object]] = []
    extra_moves = 0
    error_type: str | None = None
    first_error_step: int | None = None
    step_num = 0

    for raw_move in moves:
        if current.is_canonical():
            extra_moves += 1
            continue

        step_num += 1
        parsed_name: str = str(raw_move).strip()
        parsed_row: int | None = None
        try:
            parsed_name, parsed_row = parse_move_spec(raw_move)
            next_board, changed = apply_move(current, raw_move)
            steps.append(
                {
                    "n": step_num,
                    "move": parsed_name,
                    "row": parsed_row,
                    "legal": True,
                    "board_after": [list(r) for r in next_board.grid],
                    "changed_cells": changed,
                    "error": None,
                }
            )
            current = next_board
        except YupanaOverflowError as exc:
            error_type = "overflow"
            first_error_step = step_num
            steps.append(
                {
                    "n": step_num,
                    "move": parsed_name,
                    "row": parsed_row,
                    "legal": False,
                    "board_after": [list(r) for r in current.grid],
                    "changed_cells": [],
                    "error": str(exc),
                }
            )
            break
        except ValueError as exc:
            msg = str(exc)
            error_type = (
                "precondition_failed"
                if msg.startswith("precondition_failed:")
                else "unparseable"
            )
            first_error_step = step_num
            steps.append(
                {
                    "n": step_num,
                    "move": parsed_name,
                    "row": parsed_row,
                    "legal": False,
                    "board_after": [list(r) for r in current.grid],
                    "changed_cells": [],
                    "error": msg,
                }
            )
            break

    if error_type is not None:
        solved = False
    elif current.is_canonical():
        solved = True
    else:
        solved = False
        error_type = "stopped_early"
        first_error_step = step_num + 1

    num_legal = sum(1 for s in steps if s["legal"])
    return {
        "solved": solved,
        "clean_solved": solved and extra_moves == 0,
        "error_type": error_type,
        "first_error_step": first_error_step,
        "extra_moves": extra_moves,
        "missing_done": solved and not has_done,
        "num_legal_steps": num_legal,
        "final_board": [list(r) for r in current.grid],
        "steps": steps,
    }


def simplify_with_trace_steps(board: YupanaBoard) -> list[dict[str, object]]:
    """Return the reference ``simplify_with_trace`` trajectory in ``validate_trace`` step format.

    Note: This reference trajectory is for comparison only, not a unique answer key.
    """
    _, raw_moves = simplify_with_trace(board)
    move_specs = [f"{step.move}@{step.row}" for step in raw_moves]
    validated = validate_trace(board, move_specs, has_done=True)
    assert validated["solved"] is True
    return validated["steps"]  # type: ignore[return-value]


def _is_canonical_row(row_counts: tuple[int, int, int, int]) -> bool:
    if any(c > 1 for c in row_counts):
        return False
    active = frozenset(col for col, cnt in zip(COLUMNS, row_counts) if cnt == 1)
    return active in _CANONICAL_PATTERNS


def _bfs_single_row_min_moves(
    start: tuple[int, int, int, int], *, allow_pisqa: bool
) -> int:
    """Exact shortest move sequence length to make a single row canonical.

    Each ``pisqa`` removes 2 seeds from C5 (carrying 1 seed to the next row).
    """
    if _is_canonical_row(start):
        return 0

    visited: set[tuple[int, int, int, int]] = {start}
    queue: deque[tuple[tuple[int, int, int, int], int]] = deque([(start, 0)])

    while queue:
        (c5, c3, c2, c1), dist = queue.popleft()
        neighbors: list[tuple[int, int, int, int]] = []
        if c2 >= 2:  # iskay
            neighbors.append((c5, c3 + 1, c2 - 2, c1 + 1))
        if c3 >= 2:  # kimsa
            neighbors.append((c5 + 1, c3 - 2, c2, c1 + 1))
        if allow_pisqa and c5 >= 2:  # pisqa (carry out)
            neighbors.append((c5 - 2, c3, c2, c1))
        if c1 >= 2:  # kikin-2
            neighbors.append((c5, c3, c2 + 1, c1 - 2))
        if c1 >= 3:  # kikin-3
            neighbors.append((c5, c3 + 1, c2, c1 - 3))
        if c1 >= 5:  # kikin-5
            neighbors.append((c5 + 1, c3, c2, c1 - 5))
        if c1 >= 1 and c2 >= 1:  # pichana-1-2
            neighbors.append((c5, c3 + 1, c2 - 1, c1 - 1))
        if c2 >= 1 and c3 >= 1:  # pichana-2-3
            neighbors.append((c5 + 1, c3 - 1, c2 - 1, c1))

        next_dist = dist + 1
        for nxt in neighbors:
            if _is_canonical_row(nxt):
                return next_dist
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, next_dist))

    raise YupanaOverflowError("Row cannot be simplified without overflowing top row")


def shortest_solution_length(board: YupanaBoard) -> int:
    """Compute the exact BFS shortest legal move sequence length to simplify ``board``.

    Because the number of ``pisqa`` carries out of each row is uniquely determined
    by arithmetic place value and incoming carries only monotonically enable moves,
    the global shortest path decomposes into 5 exact single-row BFS shortest paths.
    """
    if board.to_int() > MAX_VALUE:
        raise YupanaOverflowError(
            f"Board value {board.to_int()} exceeds maximum {MAX_VALUE}"
        )

    total_moves = 0
    carry_in = 0
    # Bottom-up: row 1 (idx 4) .. row 10000 (idx 0).
    for r_idx in range(len(ROWS) - 1, -1, -1):
        c5, c3, c2, c1 = board.grid[r_idx]
        c1_eff = c1 + carry_in
        row_total = 5 * c5 + 3 * c3 + 2 * c2 + c1_eff
        carry_out = row_total // 10
        allow_pisqa = r_idx > 0
        if not allow_pisqa and carry_out > 0:
            raise YupanaOverflowError(
                f"Carry out of row {ROWS[0]} exceeds maximum value {MAX_VALUE}"
            )
        total_moves += _bfs_single_row_min_moves(
            (c5, c3, c2, c1_eff), allow_pisqa=allow_pisqa
        )
        carry_in = carry_out

    return total_moves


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
