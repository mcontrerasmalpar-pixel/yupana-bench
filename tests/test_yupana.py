"""Tests for the Tawa Pukllay yupana board, converter, moves, and serialization."""

from __future__ import annotations

import itertools
import random

import pytest

from yupana_bench.yupana import (
    CANONICAL_DIGITS,
    COLUMNS,
    MAX_VALUE,
    ROWS,
    SERIALIZATION_COUNTS,
    SERIALIZATION_O,
    YupanaBoard,
    YupanaOverflowError,
    decimal_to_yupana,
    parse_ascii_table,
    simplify,
    simplify_with_trace,
    stack_boards,
    yupana_to_decimal,
)


def _brute_force_min_seeds_all_one_per_cell() -> dict[int, tuple[int, int]]:
    """Compute (min_seeds, num_optimal_boards) over all 2^20 one-per-cell boards."""
    row_subsets: list[tuple[int, int]] = []
    for mask in range(16):
        s_val = 0
        s_cnt = 0
        for bit, col in enumerate(COLUMNS):
            if mask & (1 << bit):
                s_val += col
                s_cnt += 1
        row_subsets.append((s_val, s_cnt))

    dp: dict[int, tuple[int, int]] = {0: (0, 1)}
    for row in reversed(ROWS):  # 1, 10, 100, 1000, 10000
        next_dp: dict[int, tuple[int, int]] = {}
        for val, (seeds, ways) in dp.items():
            for sub_val, sub_seeds in row_subsets:
                nv = val + row * sub_val
                if nv > MAX_VALUE:
                    continue
                ns = seeds + sub_seeds
                cur = next_dp.get(nv)
                if cur is None or ns < cur[0]:
                    next_dp[nv] = (ns, ways)
                elif ns == cur[0]:
                    next_dp[nv] = (ns, cur[1] + ways)
        dp = next_dp
    return dp


def test_brute_force_all_0_to_99999_roundtrip_and_unique_minimum() -> None:
    """For all n in 0..99999, encode/decode round-trips and is uniquely minimal."""
    optimal = _brute_force_min_seeds_all_one_per_cell()

    for n in range(MAX_VALUE + 1):
        board = decimal_to_yupana(n)
        assert yupana_to_decimal(board) == n
        assert board.is_canonical()
        min_seeds, optimal_count = optimal[n]
        assert board.total_seeds() == min_seeds
        assert optimal_count == 1, f"Expected unique minimum-seed board for {n}"


def test_canonical_digit_encodings_match_spec() -> None:
    expected = {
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
    assert CANONICAL_DIGITS == expected
    for digit, cols in expected.items():
        board = decimal_to_yupana(digit)
        active = frozenset(c for c in COLUMNS if board.get(1, c) == 1)
        assert active == cols
        assert yupana_to_decimal(board) == digit


def test_manual_number_examples_section_2() -> None:
    """Examples from Section 2 of the manual (p. 2): 97, 374, 2026."""
    b97 = decimal_to_yupana(97)
    assert b97.row_counts(10) == (1, 1, 0, 1)  # 9 = 5+3+1
    assert b97.row_counts(1) == (1, 0, 1, 0)   # 7 = 5+2
    assert b97.to_int() == 97

    b374 = decimal_to_yupana(374)
    assert b374.row_counts(100) == (0, 1, 0, 0)  # 3
    assert b374.row_counts(10) == (1, 0, 1, 0)   # 7 = 5+2
    assert b374.row_counts(1) == (0, 1, 0, 1)    # 4 = 3+1
    assert b374.to_int() == 374

    b2026 = decimal_to_yupana(2026)
    assert b2026.row_counts(1000) == (0, 0, 1, 0)  # 2
    assert b2026.row_counts(100) == (0, 0, 0, 0)   # 0
    assert b2026.row_counts(10) == (0, 0, 1, 0)    # 2
    assert b2026.row_counts(1) == (1, 0, 0, 1)     # 6 = 5+1
    assert b2026.to_int() == 2026


def test_manual_addition_example_1_546_plus_433() -> None:
    """Manual Section 4.1 Example 1 (pp. 4-5): 546 + 433 = 979 (typo '346+433' on p. 5)."""
    stacked = decimal_to_yupana(546) + decimal_to_yupana(433)
    assert stacked.to_int() == 979
    assert not stacked.is_canonical()

    result, trace = simplify_with_trace(stacked)
    assert result == decimal_to_yupana(979)
    assert result.is_canonical()
    assert [(step.move, step.row) for step in trace] == [
        ("kimsa", 10),
        ("kikin-2", 10),
    ]


def test_manual_addition_example_2_3781_plus_428() -> None:
    """Manual Section 4.1 Example 2 (pp. 5-6): 3781 + 428 = 4209."""
    stacked = decimal_to_yupana(3781) + decimal_to_yupana(428)
    assert stacked.to_int() == 4209
    assert not stacked.is_canonical()

    result, trace = simplify_with_trace(stacked)
    assert result == decimal_to_yupana(4209)
    assert result.is_canonical()
    assert [(step.move, step.row) for step in trace] == [
        ("pichana-2-3", 10),
        ("pisqa", 10),
        ("kikin-2", 100),
        ("iskay", 100),
        ("kimsa", 100),
        ("kikin-2", 100),
        ("pisqa", 100),
    ]


@pytest.mark.parametrize(
    ("cells", "expected_value", "expected_move"),
    [
        ({(1, 2): 2}, 4, "iskay"),
        ({(1, 3): 2}, 6, "kimsa"),
        ({(1, 5): 2}, 10, "pisqa"),
        ({(1, 1): 2}, 2, "kikin-2"),
        ({(1, 1): 3}, 3, "kikin-3"),
        ({(1, 1): 5}, 5, "kikin-5"),
        ({(1, 1): 1, (1, 2): 1}, 3, "pichana-1-2"),
        ({(1, 2): 1, (1, 3): 1}, 5, "pichana-2-3"),
    ],
)
def test_individual_moves(
    cells: dict[tuple[int, int], int],
    expected_value: int,
    expected_move: str,
) -> None:
    board = YupanaBoard.from_cells(cells)
    result, trace = simplify_with_trace(board)
    assert result == decimal_to_yupana(expected_value)
    assert result.is_canonical()
    assert len(trace) == 1
    assert trace[0].move == expected_move


def test_exhaustive_single_row_simplify_counts_0_to_11() -> None:
    """Exhaustive check on row 1 with counts 0..11 per cell (12^4 = 20,736 states)."""
    empty_top = ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))
    for c5, c3, c2, c1 in itertools.product(range(12), repeat=4):
        board = YupanaBoard(empty_top + ((c5, c3, c2, c1),))
        expected_val = board.to_int()
        simplified = simplify(board)
        assert simplified.to_int() == expected_val
        assert simplified.is_canonical()
        assert simplified == decimal_to_yupana(expected_val)


def test_simplify_property_random_arbitrary_stacked_boards() -> None:
    """Property: simplify(b).to_int() == b.to_int() for arbitrary stacked boards."""
    rng = random.Random(1337)
    tested = 0
    while tested < 500:
        grid = tuple(
            tuple(rng.randint(0, 6) if r > 0 else rng.randint(0, 2) for _ in range(4))
            for r in range(5)
        )
        board = YupanaBoard(grid)  # type: ignore[arg-type]
        val = board.to_int()
        if val > MAX_VALUE:
            continue
        simplified = simplify(board)
        assert simplified.to_int() == val
        assert simplified.is_canonical()
        assert simplified == decimal_to_yupana(val)
        tested += 1


def test_simplify_random_stacked_boards() -> None:
    """simplify(stack_boards(encode(a) for a in addends)) == encode(sum(addends))."""
    rng = random.Random(2026)

    edge_cases = [
        [0, 0],
        [99999, 0],
        [9999, 1],
        [49999, 50000],
        [33333, 33333, 33333],
        [9999, 9999, 9999, 9999, 9999],
        [11111, 11111, 11111, 11111, 11111],
        [5555, 5555, 5555, 5555],
    ]
    for addends in edge_cases:
        stacked = stack_boards(decimal_to_yupana(a) for a in addends)
        assert stacked.to_int() == sum(addends)
        simplified = simplify(stacked)
        assert simplified == decimal_to_yupana(sum(addends))
        assert simplified.is_canonical()

    for _ in range(500):
        num_addends = rng.randint(2, 6)
        remaining = MAX_VALUE
        addends = []
        for i in range(num_addends):
            if i == num_addends - 1:
                val = rng.randint(0, remaining)
            else:
                upper = min(remaining, MAX_VALUE // num_addends + rng.randint(0, 5000))
                val = rng.randint(0, upper)
            addends.append(val)
            remaining -= val

        stacked = stack_boards(decimal_to_yupana(a) for a in addends)
        assert stacked.to_int() == sum(addends)
        simplified = simplify(stacked)
        assert simplified == decimal_to_yupana(sum(addends))
        assert simplified.is_canonical()


def test_to_ascii_fixed_column_width_independent_of_content() -> None:
    """Header and separator widths must not change with cell content."""
    empty_counts = YupanaBoard.empty().to_ascii(SERIALIZATION_COUNTS).splitlines()
    stacked_counts = (
        YupanaBoard.from_cells({(1, 1): 9, (10, 3): 12})
        .to_ascii(SERIALIZATION_COUNTS)
        .splitlines()
    )
    assert empty_counts[0] == stacked_counts[0]
    assert empty_counts[1] == stacked_counts[1]
    assert len(empty_counts[2]) == len(stacked_counts[6])

    empty_o = YupanaBoard.empty().to_ascii(SERIALIZATION_O).splitlines()
    stacked_o = (
        YupanaBoard.from_cells({(1, 1): 4, (10, 3): 2})
        .to_ascii(SERIALIZATION_O)
        .splitlines()
    )
    assert empty_o[0] == stacked_o[0]
    assert empty_o[1] == stacked_o[1]
    assert len(empty_o[2]) == len(stacked_o[6])


def test_ascii_table_roundtrip_strict_and_lenient_modes() -> None:
    for n in (0, 1, 9, 97, 374, 2026, 3781, 4209, 99999):
        board = decimal_to_yupana(n)
        for ser in (SERIALIZATION_COUNTS, SERIALIZATION_O):
            rendered = board.to_ascii(serialization=ser)
            parsed, mode = parse_ascii_table(rendered, serialization=ser, strict=True)
            assert parsed == board
            assert mode == "strict"
            assert YupanaBoard.from_ascii(rendered, serialization=ser, strict=True) == board

    # Stacked board: strict matches its own serialization, fails on the other, lenient recovers.
    stacked = stack_boards(decimal_to_yupana(x) for x in (546, 433, 546))
    rendered_counts = stacked.to_ascii(SERIALIZATION_COUNTS)
    rendered_o = stacked.to_ascii(SERIALIZATION_O)

    with pytest.raises(ValueError):
        parse_ascii_table(rendered_o, serialization=SERIALIZATION_COUNTS, strict=True)
    with pytest.raises(ValueError):
        YupanaBoard.from_ascii(rendered_o, serialization=SERIALIZATION_COUNTS, strict=True)

    parsed_fallback, mode_fallback = parse_ascii_table(
        rendered_o, serialization=SERIALIZATION_COUNTS, strict=False
    )
    assert parsed_fallback == stacked
    assert mode_fallback == "lenient"

    parsed_fallback2, mode_fallback2 = parse_ascii_table(
        rendered_counts, serialization=SERIALIZATION_O, strict=False
    )
    assert parsed_fallback2 == stacked
    assert mode_fallback2 == "lenient"


def test_parse_ascii_table_rejects_unicode_digits_and_never_crashes() -> None:
    # Unicode superscript '²' and Arabic-Indic '٣' must NOT pass [0-9]+ regex.
    unicode_digit_table = (
        "10000 | 0 | 0 | 0 | 0\n"
        " 1000 | 0 | 0 | 0 | 0\n"
        "  100 | 0 | 0 | 0 | 0\n"
        "   10 | 0 | ² | 0 | 0\n"
        "    1 | 0 | 0 | 0 | ٣\n"
    )
    with pytest.raises(ValueError):
        parse_ascii_table(unicode_digit_table, strict=False)

    # Arbitrary / adversarial text must only raise ValueError, never crash.
    rng = random.Random(99)
    alphabet = "0123456789oO*●.|-\n\r\t abcXYZ²٣\x00😀"
    samples = [
        "",
        "   \n\n  ",
        "|||||||",
        "10000 | . | . | . | .",
        "Row | 5 | 3 | 2 | 1\n" + "10000 | 1 | 2 | 3 | 4\n" * 6,
        "10000 | -1 | 0 | 0 | 0\n1000 | 0 | 0 | 0 | 0\n100 | 0 | 0 | 0 | 0\n10 | 0 | 0 | 0 | 0\n1 | 0 | 0 | 0 | 0",
    ]
    for _ in range(300):
        length = rng.randint(0, 120)
        samples.append("".join(rng.choice(alphabet) for _ in range(length)))

    for text in samples:
        try:
            board, mode = parse_ascii_table(text, strict=False)
            assert isinstance(board, YupanaBoard)
            assert mode in ("strict", "lenient")
        except ValueError:
            pass


def test_overflow_and_invalid_inputs() -> None:
    with pytest.raises(YupanaOverflowError):
        decimal_to_yupana(MAX_VALUE + 1)

    with pytest.raises(ValueError):
        decimal_to_yupana(-1)

    with pytest.raises(TypeError):
        decimal_to_yupana(True)  # type: ignore[arg-type]

    overflow_stacked = decimal_to_yupana(50_000) + decimal_to_yupana(50_000)
    assert overflow_stacked.to_int() == 100_000
    with pytest.raises(YupanaOverflowError):
        simplify(overflow_stacked)
