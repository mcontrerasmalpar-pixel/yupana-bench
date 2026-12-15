"""Seeded, reproducible JSONL dataset generator for yupana-bench.

Generates balanced train/test (and optional private_test) splits across three
difficulty tiers and three tasks:
  1. ``yupana_to_decimal`` (primary): canonical yupana boards -> decimal sum
  2. ``yupana_simplify`` (secondary): stacked unsimplified board -> canonical board
  3. ``decimal_to_decimal`` (control): decimal addends -> decimal sum

CLI usage:
    python -m yupana_bench.generate --output-dir data --seed 42
    python -m yupana_bench.generate --output-dir data --seed 42 --private-test-seed 2026
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from yupana_bench.yupana import (
    DEFAULT_SERIALIZATION,
    MAX_VALUE,
    SERIALIZATION_COUNTS,
    SERIALIZATION_O,
    decimal_to_yupana,
    simplify,
    simplify_with_trace,
    stack_boards,
)

DATASET_VERSION: str = "0.1.0"
BENCHMARK_CANARY: str = "yupana-bench:canary:7f9a3e2c-4b81-4d6e-9c12-8a5e0f4b3d71"

TASKS: tuple[str, ...] = (
    "yupana_to_decimal",
    "yupana_simplify",
    "decimal_to_decimal",
)
TASKS_V02: tuple[str, ...] = (
    "yupana_to_decimal",
    "yupana_simplify",
    "decimal_to_decimal",
    "yupana_moves",
)
TASKS_V02_EXTENDED: tuple[str, ...] = (
    "yupana_to_decimal",
    "yupana_simplify",
    "decimal_to_decimal",
    "yupana_moves",
    "decimal_to_yupana",
)


@dataclass(frozen=True)
class DifficultySpec:
    """Configuration for a benchmark difficulty tier."""

    name: str
    digits: int
    num_addends: int
    spec: str


DIFFICULTIES: tuple[DifficultySpec, ...] = (
    DifficultySpec(name="easy", digits=2, num_addends=2, spec="2x2"),
    DifficultySpec(name="medium", digits=3, num_addends=3, spec="3x3"),
    DifficultySpec(name="hard", digits=5, num_addends=3, spec="5x3"),
)
DIFFICULTIES_V02: tuple[DifficultySpec, ...] = (
    *DIFFICULTIES,
    DifficultySpec(name="hard_uniform", digits=4, num_addends=3, spec="4x3"),
)


def carry_column_positions(addends: Sequence[int]) -> list[int]:
    """Return base-10 place values (1, 10, 100, ...) that produce a carry (> 0)."""
    positions: list[int] = []
    carry = 0
    max_val = max(addends, default=0)
    place = 1
    while place <= max_val or carry > 0:
        col_sum = carry + sum((a // place) % 10 for a in addends)
        carry = col_sum // 10
        if carry > 0:
            positions.append(place)
        place *= 10
    return positions


def compute_carries(addends: Sequence[int]) -> tuple[int, int]:
    """Return ``(carries, carry_sum)`` for base-10 column addition of ``addends``.

    - ``carries``: number of decimal column positions that produce a carry (> 0).
    - ``carry_sum``: sum of carry magnitudes across all decimal columns.
    """
    carries = 0
    carry_sum = 0
    carry = 0
    max_val = max(addends, default=0)
    place = 1
    while place <= max_val or carry > 0:
        col_sum = carry + sum((a // place) % 10 for a in addends)
        carry = col_sum // 10
        if carry > 0:
            carries += 1
            carry_sum += carry
        place *= 10
    return carries, carry_sum


def count_carries(addends: Sequence[int]) -> int:
    """Return the number of base-10 column positions that produce a carry (> 0)."""
    carries, _ = compute_carries(addends)
    return carries


def _canonical_addend_key(addends: Sequence[int]) -> tuple[int, ...]:
    """Sorted multiset key so permutations like (12, 34) and (34, 12) deduplicate."""
    return tuple(sorted(addends))


def _sample_addends_tuple(rng: random.Random, diff: DifficultySpec) -> tuple[int, ...]:
    """Sample one tuple of ``diff.num_addends`` integers with ``diff.digits`` digits
    whose sum is guaranteed to be ``<= MAX_VALUE`` (99,999).
    """
    low = 10 ** (diff.digits - 1)
    high = min((10**diff.digits) - 1, MAX_VALUE - (diff.num_addends - 1) * low)
    if high < low:
        raise ValueError(
            f"Impossible difficulty spec {diff.spec}: min sum exceeds {MAX_VALUE}"
        )

    while True:
        candidate = tuple(rng.randint(low, high) for _ in range(diff.num_addends))
        if sum(candidate) <= MAX_VALUE:
            return candidate


def _sample_unique_problems(
    rng: random.Random,
    diff: DifficultySpec,
    count: int,
    exclude_keys: set[tuple[int, ...]],
) -> list[tuple[int, ...]]:
    """Sample ``count`` addend tuples unique up to permutation, avoiding ``exclude_keys``."""
    chosen: list[tuple[int, ...]] = []
    seen = set(exclude_keys)
    max_attempts = max(count * 300, 10_000)
    attempts = 0
    while len(chosen) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Could not sample {count} unique problems for difficulty {diff.name!r}"
            )
        cand = _sample_addends_tuple(rng, diff)
        key = _canonical_addend_key(cand)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(cand)
    return chosen


def _serialization_description(serialization: str) -> str:
    if serialization in (SERIALIZATION_COUNTS, "ascii_table"):
        return "non-negative integers (0, 1, 2, ...)"
    if serialization == SERIALIZATION_O:
        return "'.' for 0 seeds and repeated 'o' for 1 or more seeds"
    raise ValueError(f"Unsupported yupana serialization: {serialization!r}")


_MOVES_RULES_TABLE: str = (
    "Legal Tawa Pukllay moves (apply to target row r in {1, 10, 100, 1000, 10000}):\n"
    "- iskay@r       : requires >=2 in C2 -> C2-2, C3+1, C1+1\n"
    "- kimsa@r       : requires >=2 in C3 -> C3-2, C5+1, C1+1\n"
    "- pisqa@r       : requires >=2 in C5 -> C5-2, C1+1 in row 10*r (illegal at row 10000)\n"
    "- kikin-2@r     : requires >=2 in C1 -> C1-2, C2+1\n"
    "- kikin-3@r     : requires >=3 in C1 -> C1-3, C3+1\n"
    "- kikin-5@r     : requires >=5 in C1 -> C1-5, C5+1\n"
    "- pichana-1-2@r : requires >=1 in C1 and C2 -> C1-1, C2-1, C3+1\n"
    "- pichana-2-3@r : requires >=1 in C2 and C3 -> C2-1, C3-1, C5+1"
)


def _select_train_worked_example(
    seed: int = 42, serialization: str = DEFAULT_SERIALIZATION
) -> tuple[str, str]:
    """Select one deterministic worked example from TRAIN (with a carry move)
    for inclusion in ``yupana_moves`` prompts.

    Returns ``(pair_id, formatted_example_block)``.
    """
    rng = random.Random(seed)
    used: set[tuple[int, ...]] = set()
    chosen_pid: str | None = None
    chosen_addends: tuple[int, ...] | None = None

    for diff in DIFFICULTIES:
        problems = _sample_unique_problems(rng, diff, 50, used)
        used.update(_canonical_addend_key(p) for p in problems)
        if chosen_pid is None:
            for idx, addends in enumerate(problems):
                stacked = stack_boards(decimal_to_yupana(a) for a in addends)
                _, moves = simplify_with_trace(stacked)
                if 3 <= len(moves) <= 5 and any(m.move == "pisqa" for m in moves):
                    chosen_pid = f"train-{diff.name}-{idx:04d}"
                    chosen_addends = addends
                    break

    assert chosen_pid is not None and chosen_addends is not None
    stacked = stack_boards(decimal_to_yupana(a) for a in chosen_addends)
    _, moves = simplify_with_trace(stacked)
    move_lines = "\n".join(
        f"{i}. {m.move}@{m.row}" for i, m in enumerate(moves, start=1)
    )
    example_block = (
        f"Worked example (from train, {chosen_pid}):\n"
        f"Stacked board:\n{stacked.to_ascii(serialization=serialization)}\n"
        f"Answer:\n{move_lines}\nDONE"
    )
    return chosen_pid, example_block


def _build_prompt(
    task: str,
    addends: Sequence[int],
    answer: int,
    serialization: str,
    *,
    worked_example: str | None = None,
) -> tuple[str, str | None, list[str] | None]:
    """Build ``(prompt, answer_board_or_none, reference_moves_or_none)``."""
    if task == "decimal_to_decimal":
        expr = " + ".join(str(a) for a in addends)
        prompt = (
            "Compute the sum of the following numbers.\n"
            f"{expr}\n\n"
            "End your response with a single line in the exact format:\n"
            "Answer: <integer>"
        )
        return prompt, None, None

    boards = [decimal_to_yupana(a) for a in addends]
    format_desc = _serialization_description(serialization)

    if task == "yupana_to_decimal":
        rendered_boards = "\n\n".join(
            f"Board {i}:\n{b.to_ascii(serialization=serialization)}"
            for i, b in enumerate(boards, start=1)
        )
        prompt = (
            "You are given numbers represented on a 5x4 Inca yupana board "
            "(Tawa Pukllay method).\n"
            "Rows represent powers of 10 (10000, 1000, 100, 10, 1) and columns "
            "represent weights (5, 3, 2, 1).\n"
            f"Each cell value is (row x column x seed count), with counts written as {format_desc}.\n"
            "Compute the sum of the boards below and output the result as a "
            "standard decimal integer.\n\n"
            f"{rendered_boards}\n\n"
            "End your response with a single line in the exact format:\n"
            "Answer: <integer>"
        )
        return prompt, None, None

    if task == "yupana_simplify":
        stacked = stack_boards(boards)
        canonical = simplify(stacked)
        assert canonical == decimal_to_yupana(answer), (
            f"Simplified board mismatch for addends={addends}, answer={answer}"
        )
        prompt = (
            "You are given an unsimplified (stacked) 5x4 Inca yupana board "
            "(Tawa Pukllay method).\n"
            "Rows represent powers of 10 (10000, 1000, 100, 10, 1) and columns "
            "represent weights (5, 3, 2, 1).\n"
            f"Each cell value is (row x column x seed count), with counts written as {format_desc}.\n"
            "Simplify the board to its unique canonical form (fewest seeds per row, "
            "at most one seed per cell: 0={}, 1={1}, 2={2}, 3={3}, 4={3,1}, "
            "5={5}, 6={5,1}, 7={5,2}, 8={5,3}, 9={5,3,1}).\n\n"
            "Stacked board:\n"
            f"{stacked.to_ascii(serialization=serialization)}\n\n"
            'End your response with "Answer:" followed on the next line by the '
            "canonical 5x4 ASCII table in the exact same format:\n"
            "Answer:\n"
            "<table here>"
        )
        return prompt, canonical.to_ascii(serialization=serialization), None

    if task == "yupana_moves":
        stacked = stack_boards(boards)
        canonical, moves = simplify_with_trace(stacked)
        assert canonical == decimal_to_yupana(answer)
        ref_moves = [f"{m.move}@{m.row}" for m in moves]
        example_section = f"\n\n{worked_example}" if worked_example else ""
        prompt = (
            "You are given an unsimplified (stacked) 5x4 Inca yupana board "
            "(Tawa Pukllay method).\n"
            "Rows represent powers of 10 (10000, 1000, 100, 10, 1) and columns "
            "represent weights (5, 3, 2, 1).\n"
            "Columns from left to right are C5, C3, C2, C1 (column 5 is leftmost; column 1 is rightmost).\n"
            f"Each cell value is (row x column x seed count), with counts written as {format_desc}.\n"
            "Provide a legal sequence of Tawa Pukllay moves that reduces the stacked "
            "board to its unique canonical form (fewest seeds per row, max 1 seed per cell).\n\n"
            f"{_MOVES_RULES_TABLE}"
            f"{example_section}\n\n"
            "Now solve this board:\n"
            "Stacked board:\n"
            f"{stacked.to_ascii(serialization=serialization)}\n\n"
            'Output one move per line as "N. move@row", then DONE on its own line '
            "(if already canonical, output DONE immediately).\n"
            "End your response with:\n"
            "Answer:\n"
            "1. <move>@<row>\n"
            "...\n"
            "DONE"
        )
        return prompt, canonical.to_ascii(serialization=serialization), ref_moves

    if task == "decimal_to_yupana":
        canonical = decimal_to_yupana(answer)
        prompt = (
            "Convert the following decimal integer to its unique canonical 5x4 "
            "Inca yupana board (Tawa Pukllay method).\n"
            "Rows represent powers of 10 (10000, 1000, 100, 10, 1) and columns "
            "represent weights (5, 3, 2, 1).\n"
            f"Each cell value is (row x column x seed count), with counts written as {format_desc}.\n"
            "Use the canonical minimum-seed, max-one-seed-per-cell encoding "
            "(0={}, 1={1}, 2={2}, 3={3}, 4={3,1}, 5={5}, 6={5,1}, 7={5,2}, "
            "8={5,3}, 9={5,3,1}).\n\n"
            f"Decimal number: {answer}\n\n"
            'End your response with "Answer:" followed on the next line by the '
            "canonical 5x4 ASCII table:\n"
            "Answer:\n"
            "<table here>"
        )
        return prompt, canonical.to_ascii(serialization=serialization), None

    raise ValueError(f"Unknown task: {task!r}")


def _resolve_profile(profile: str) -> tuple[tuple[DifficultySpec, ...], tuple[str, ...]]:
    if profile == "v0.1":
        return DIFFICULTIES, TASKS
    if profile == "v0.2":
        return DIFFICULTIES, TASKS_V02
    if profile == "v0.2_extended":
        return DIFFICULTIES_V02, TASKS_V02_EXTENDED
    raise ValueError(
        f"Unsupported dataset profile: {profile!r}; expected 'v0.1', 'v0.2', or 'v0.2_extended'"
    )


def generate_split_records(
    *,
    split: str,
    seed: int,
    per_cell: int,
    serialization: str = DEFAULT_SERIALIZATION,
    dataset_version: str = DATASET_VERSION,
    exclude_keys: set[tuple[int, ...]] | None = None,
    include_seed: bool = True,
    profile: str = "v0.1",
    worked_example: str | None = None,
) -> tuple[list[dict[str, Any]], set[tuple[int, ...]], dict[str, dict[str, int]]]:
    """Generate deterministic dataset records for a single split.

    For each difficulty tier, samples ``per_cell`` permutation-unique addend
    tuples and emits paired records (sharing ``pair_id``) across all tasks in ``profile``.

    Returns:
        ``(records, used_sorted_keys, carries_histogram_by_difficulty)``.
    """
    if per_cell < 1:
        raise ValueError(f"per_cell must be >= 1, got {per_cell}")

    difficulties, tasks = _resolve_profile(profile)
    rng = random.Random(seed)
    excluded = set(exclude_keys) if exclude_keys else set()
    used_keys: set[tuple[int, ...]] = set()
    records: list[dict[str, Any]] = []
    carries_histogram: dict[str, dict[str, int]] = {}

    for diff in difficulties:
        problems = _sample_unique_problems(rng, diff, per_cell, excluded | used_keys)
        used_keys.update(_canonical_addend_key(p) for p in problems)

        # Count carries once per unique problem for this difficulty.
        carry_counts: Counter[int] = Counter()
        problem_carries: list[tuple[int, int]] = []
        for addends in problems:
            c, c_sum = compute_carries(addends)
            carry_counts[c] += 1
            problem_carries.append((c, c_sum))
        carries_histogram[diff.name] = {
            str(k): carry_counts[k] for k in sorted(carry_counts)
        }

        for task in tasks:
            representation = "decimal" if task == "decimal_to_decimal" else "yupana"
            record_serialization = (
                "decimal" if representation == "decimal" else serialization
            )

            for idx, (addends, (carries, carry_sum)) in enumerate(
                zip(problems, problem_carries)
            ):
                answer = sum(addends)
                assert answer <= MAX_VALUE
                prompt, answer_board, ref_moves = _build_prompt(
                    task,
                    addends,
                    answer,
                    serialization,
                    worked_example=worked_example,
                )

                record: dict[str, Any] = {
                    "id": f"{split}-{task}-{diff.name}-{idx:04d}",
                    "pair_id": f"{split}-{diff.name}-{idx:04d}",
                    "split": split,
                    "task": task,
                    "representation": representation,
                    "serialization": record_serialization,
                    "difficulty": diff.name,
                    "difficulty_spec": diff.spec,
                    "addends": list(addends),
                    "answer": answer,
                    "carries": carries,
                    "carry_sum": carry_sum,
                    "prompt": prompt,
                    "dataset_version": dataset_version,
                    "canary": BENCHMARK_CANARY,
                }
                if include_seed:
                    record["seed"] = seed
                if answer_board is not None:
                    record["answer_board"] = answer_board
                if ref_moves is not None:
                    record["reference_moves"] = ref_moves
                records.append(record)

    return records, used_keys, carries_histogram


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> str:
    """Write records as deterministic UTF-8 JSONL (LF newlines) and return SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
        for rec in records
    )
    raw = payload.encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _write_json_lf(path: Path, data: dict[str, Any]) -> None:
    """Write pretty JSON using UTF-8 with LF newlines (deterministic on Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path.write_bytes(raw)


def generate_dataset(
    *,
    output_dir: str | Path,
    seed: int = 42,
    private_test_seed: int | None = None,
    train_per_cell: int = 50,
    test_per_cell: int = 100,
    serialization: str = DEFAULT_SERIALIZATION,
    dataset_version: str = DATASET_VERSION,
    profile: str = "v0.1",
) -> dict[str, Any]:
    """Generate ``train.jsonl``, ``test.jsonl``, and public ``manifest.json``.

    When ``private_test_seed`` is provided, also writes ``private_test.jsonl``
    (with ``seed`` omitted from rows) and ``manifest_private.json`` without
    leaking the private seed into ``manifest.json``.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    difficulties, tasks = _resolve_profile(profile)

    train_seed = seed
    test_seed = seed + 1

    few_shot_pair_id: str | None = None
    worked_example: str | None = None
    if "yupana_moves" in tasks:
        few_shot_pair_id, worked_example = _select_train_worked_example(
            seed=train_seed, serialization=serialization
        )

    train_records, train_used, train_hist = generate_split_records(
        split="train",
        seed=train_seed,
        per_cell=train_per_cell,
        serialization=serialization,
        dataset_version=dataset_version,
        include_seed=True,
        profile=profile,
        worked_example=worked_example,
    )
    test_records, test_used, test_hist = generate_split_records(
        split="test",
        seed=test_seed,
        per_cell=test_per_cell,
        serialization=serialization,
        dataset_version=dataset_version,
        exclude_keys=train_used,
        include_seed=True,
        profile=profile,
        worked_example=worked_example,
    )

    public_manifest: dict[str, Any] = {
        "dataset_version": dataset_version,
        "dataset_profile": profile,
        "canary": BENCHMARK_CANARY,
        "seed": seed,
        "serialization": serialization,
        "train_per_cell": train_per_cell,
        "test_per_cell": test_per_cell,
        "few_shot_example_pair_id": few_shot_pair_id,
        "difficulties": [
            {
                "name": d.name,
                "spec": d.spec,
                "digits": d.digits,
                "num_addends": d.num_addends,
            }
            for d in difficulties
        ],
        "tasks": list(tasks),
        "max_value": MAX_VALUE,
        "carries_histogram": {
            "train": train_hist,
            "test": test_hist,
        },
        "files": {
            "train.jsonl": {
                "rows": len(train_records),
                "seed": train_seed,
                "sha256": _write_jsonl(out / "train.jsonl", train_records),
            },
            "test.jsonl": {
                "rows": len(test_records),
                "seed": test_seed,
                "sha256": _write_jsonl(out / "test.jsonl", test_records),
            },
        },
    }
    _write_json_lf(out / "manifest.json", public_manifest)

    if private_test_seed is not None:
        private_records, _, private_hist = generate_split_records(
            split="private_test",
            seed=private_test_seed,
            per_cell=test_per_cell,
            serialization=serialization,
            dataset_version=dataset_version,
            exclude_keys=train_used | test_used,
            include_seed=False,
            profile=profile,
            worked_example=worked_example,
        )
        private_manifest: dict[str, Any] = {
            "dataset_version": dataset_version,
            "canary": BENCHMARK_CANARY,
            "public_seed": seed,
            "private_test_seed": private_test_seed,
            "serialization": serialization,
            "test_per_cell": test_per_cell,
            "carries_histogram": {
                "private_test": private_hist,
            },
            "files": {
                "private_test.jsonl": {
                    "rows": len(private_records),
                    "sha256": _write_jsonl(out / "private_test.jsonl", private_records),
                },
            },
        }
        _write_json_lf(out / "manifest_private.json", private_manifest)

    return public_manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate seeded yupana-bench JSONL datasets."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Output directory for JSONL files and manifest.json (default: data).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed for train and public test splits (default: 42).",
    )
    parser.add_argument(
        "--private-test-seed",
        type=int,
        default=None,
        help="Optional separate seed for private_test.jsonl and manifest_private.json.",
    )
    parser.add_argument(
        "--train-per-cell",
        type=int,
        default=50,
        help="Examples per (difficulty, task) cell in train.jsonl (default: 50).",
    )
    parser.add_argument(
        "--test-per-cell",
        type=int,
        default=100,
        help="Examples per (difficulty, task) cell in test.jsonl (default: 100).",
    )
    parser.add_argument(
        "--serialization",
        choices=[SERIALIZATION_COUNTS, SERIALIZATION_O],
        default=DEFAULT_SERIALIZATION,
        help=f"Yupana ASCII serialization (default: {DEFAULT_SERIALIZATION}).",
    )
    parser.add_argument(
        "--version",
        default=DATASET_VERSION,
        help=f"Dataset version tag (default: {DATASET_VERSION}).",
    )
    parser.add_argument(
        "--dataset-profile",
        choices=["v0.1", "v0.2", "v0.2_extended"],
        default="v0.1",
        help="Dataset profile: 'v0.1' (3 tasks), 'v0.2' (+yupana_moves over same pair_ids), or 'v0.2_extended' (+decimal_to_yupana, +hard_uniform).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    manifest = generate_dataset(
        output_dir=args.output_dir,
        seed=args.seed,
        private_test_seed=args.private_test_seed,
        train_per_cell=args.train_per_cell,
        test_per_cell=args.test_per_cell,
        serialization=args.serialization,
        dataset_version=args.version,
        profile=args.dataset_profile,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
