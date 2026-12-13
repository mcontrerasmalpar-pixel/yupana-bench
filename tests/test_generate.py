"""Tests for yupana_bench.generate (dataset determinism, schema, balance, splits)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from yupana_bench.generate import (
    BENCHMARK_CANARY,
    DATASET_VERSION,
    DIFFICULTIES,
    TASKS,
    compute_carries,
    count_carries,
    generate_dataset,
    main as generate_main,
)
from yupana_bench.yupana import (
    MAX_VALUE,
    SERIALIZATION_COUNTS,
    SERIALIZATION_O,
    decimal_to_yupana,
    parse_ascii_table,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(
    ("addends", "expected_carries", "expected_carry_sum"),
    [
        ([546, 433], 0, 0),
        ([3781, 428], 2, 2),
        ([99, 1], 2, 2),
        ([10, 20], 0, 0),
        ([999, 999, 999], 3, 6),
        ([15000, 25000, 35000], 1, 1),
    ],
)
def test_compute_carries(
    addends: list[int], expected_carries: int, expected_carry_sum: int
) -> None:
    assert compute_carries(addends) == (expected_carries, expected_carry_sum)
    assert count_carries(addends) == expected_carries


def test_same_seed_produces_byte_identical_files_and_lf_newlines(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    manifest_a = generate_dataset(
        output_dir=dir_a,
        seed=42,
        private_test_seed=999,
        train_per_cell=10,
        test_per_cell=20,
    )
    manifest_b = generate_dataset(
        output_dir=dir_b,
        seed=42,
        private_test_seed=999,
        train_per_cell=10,
        test_per_cell=20,
    )

    assert manifest_a == manifest_b
    for fname in (
        "train.jsonl",
        "test.jsonl",
        "private_test.jsonl",
        "manifest.json",
        "manifest_private.json",
    ):
        raw_a = (dir_a / fname).read_bytes()
        raw_b = (dir_b / fname).read_bytes()
        assert raw_a == raw_b
        assert b"\r\n" not in raw_a, f"{fname} must use LF newlines"


def test_different_seed_produces_different_files(tmp_path: Path) -> None:
    dir_a = tmp_path / "seed_1"
    dir_b = tmp_path / "seed_2"

    generate_dataset(output_dir=dir_a, seed=1, train_per_cell=5, test_per_cell=5)
    generate_dataset(output_dir=dir_b, seed=2, train_per_cell=5, test_per_cell=5)

    assert (dir_a / "train.jsonl").read_bytes() != (dir_b / "train.jsonl").read_bytes()
    assert (dir_a / "test.jsonl").read_bytes() != (dir_b / "test.jsonl").read_bytes()


def test_private_seed_never_leaks_to_public_files(tmp_path: Path) -> None:
    secret_seed = 987654321
    generate_dataset(
        output_dir=tmp_path,
        seed=42,
        private_test_seed=secret_seed,
        train_per_cell=5,
        test_per_cell=5,
    )

    manifest_text = (tmp_path / "manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    assert "private_test_seed" not in manifest
    assert "private_test.jsonl" not in manifest["files"]
    assert str(secret_seed) not in manifest_text

    for pub_file in ("train.jsonl", "test.jsonl"):
        assert str(secret_seed) not in (tmp_path / pub_file).read_text(encoding="utf-8")

    # Private rows must omit the `seed` key entirely.
    private_rows = _read_jsonl(tmp_path / "private_test.jsonl")
    assert all("seed" not in row for row in private_rows)
    assert str(secret_seed) not in (tmp_path / "private_test.jsonl").read_text(
        encoding="utf-8"
    )

    # Private manifest records the private seed and SHA-256.
    priv_manifest = json.loads(
        (tmp_path / "manifest_private.json").read_text(encoding="utf-8")
    )
    assert priv_manifest["private_test_seed"] == secret_seed
    assert "private_test.jsonl" in priv_manifest["files"]


def test_default_sizes_balance_schema_pair_ids_and_dedup(tmp_path: Path) -> None:
    manifest = generate_dataset(
        output_dir=tmp_path,
        seed=42,
        private_test_seed=2026,
    )

    assert manifest["dataset_version"] == DATASET_VERSION
    assert manifest["seed"] == 42
    assert "private_test_seed" not in manifest

    train = _read_jsonl(tmp_path / "train.jsonl")
    test = _read_jsonl(tmp_path / "test.jsonl")
    private = _read_jsonl(tmp_path / "private_test.jsonl")

    assert len(train) == 9 * 50
    assert len(test) == 9 * 100
    assert len(private) == 9 * 100

    base_required = {
        "id",
        "pair_id",
        "split",
        "task",
        "representation",
        "serialization",
        "difficulty",
        "difficulty_spec",
        "addends",
        "answer",
        "carries",
        "carry_sum",
        "prompt",
        "dataset_version",
    }

    diff_map = {d.name: d for d in DIFFICULTIES}
    all_ids: set[str] = set()
    pair_to_splits: dict[str, set[str]] = defaultdict(set)
    pair_to_tasks: dict[str, set[str]] = defaultdict(set)
    pair_to_addends: dict[str, set[tuple[int, ...]]] = defaultdict(set)
    split_sorted_keys: dict[str, set[tuple[int, ...]]] = {}

    for split_name, rows, expected_per_cell in (
        ("train", train, 50),
        ("test", test, 100),
        ("private_test", private, 100),
    ):
        cell_counts = Counter((r["difficulty"], r["task"]) for r in rows)
        assert len(cell_counts) == len(DIFFICULTIES) * len(TASKS)
        assert all(cnt == expected_per_cell for cnt in cell_counts.values())

        # Check carries histogram sums to expected_per_cell per difficulty.
        if split_name in manifest["carries_histogram"]:
            for diff in DIFFICULTIES:
                hist = manifest["carries_histogram"][split_name][diff.name]
                assert sum(hist.values()) == expected_per_cell

        seen_sorted_in_split: set[tuple[int, ...]] = set()
        seen_pairs_in_split: set[str] = set()

        for row in rows:
            assert base_required.issubset(row.keys())
            if split_name == "private_test":
                assert "seed" not in row
            else:
                assert "seed" in row

            assert row["split"] == split_name
            assert row["id"] not in all_ids
            all_ids.add(row["id"])

            pair_id = row["pair_id"]
            pair_to_splits[pair_id].add(split_name)
            pair_to_tasks[pair_id].add(row["task"])
            pair_to_addends[pair_id].add(tuple(row["addends"]))

            # Track unique sorted addend multisets per pair_id within split.
            if pair_id not in seen_pairs_in_split:
                seen_pairs_in_split.add(pair_id)
                sorted_key = tuple(sorted(row["addends"]))
                assert sorted_key not in seen_sorted_in_split, (
                    f"Duplicate sorted addends {sorted_key} in {split_name}"
                )
                seen_sorted_in_split.add(sorted_key)

            addends = row["addends"]
            assert row["answer"] == sum(addends)
            assert 0 <= row["answer"] <= MAX_VALUE
            c, c_sum = compute_carries(addends)
            assert row["carries"] == c
            assert row["carry_sum"] == c_sum

            spec = diff_map[row["difficulty"]]
            assert row["difficulty_spec"] == spec.spec
            assert len(addends) == spec.num_addends
            low = 10 ** (spec.digits - 1)
            high = (10**spec.digits) - 1
            assert all(low <= a <= high for a in addends)
            assert "Answer:" in row["prompt"]

            if row["task"] == "decimal_to_decimal":
                assert row["representation"] == "decimal"
                assert row["serialization"] == "decimal"
                assert "answer_board" not in row
            else:
                assert row["representation"] == "yupana"
                assert row["serialization"] == SERIALIZATION_COUNTS
                if row["task"] == "yupana_simplify":
                    board, mode = parse_ascii_table(
                        row["answer_board"],
                        serialization=SERIALIZATION_COUNTS,
                        strict=True,
                    )
                    assert mode == "strict"
                    assert board == decimal_to_yupana(row["answer"])
                    assert board.is_canonical()
                else:
                    assert "answer_board" not in row

        split_sorted_keys[split_name] = seen_sorted_in_split

    # Every pair_id belongs to exactly one split, has all 3 tasks, and identical addends.
    for pair_id, splits in pair_to_splits.items():
        assert len(splits) == 1
        assert pair_to_tasks[pair_id] == set(TASKS)
        assert len(pair_to_addends[pair_id]) == 1

    # No sorted addend tuple appears in more than one split.
    assert split_sorted_keys["train"].isdisjoint(split_sorted_keys["test"])
    assert split_sorted_keys["train"].isdisjoint(split_sorted_keys["private_test"])
    assert split_sorted_keys["test"].isdisjoint(split_sorted_keys["private_test"])


def test_alternative_o_serialization(tmp_path: Path) -> None:
    generate_dataset(
        output_dir=tmp_path,
        seed=7,
        train_per_cell=3,
        test_per_cell=3,
        serialization=SERIALIZATION_O,
    )
    train = _read_jsonl(tmp_path / "train.jsonl")
    yupana_rows = [r for r in train if r["representation"] == "yupana"]
    assert yupana_rows
    for row in yupana_rows:
        assert row["serialization"] == SERIALIZATION_O
        assert "o" in row["prompt"] or "." in row["prompt"]
        if row["task"] == "yupana_simplify":
            board, mode = parse_ascii_table(
                row["answer_board"], serialization=SERIALIZATION_O, strict=True
            )
            assert mode == "strict"
            assert board == decimal_to_yupana(row["answer"])


def test_cli_never_prints_or_logs_private_seed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_seed = "987654321012345"
    generate_main(
        [
            "--output-dir",
            str(tmp_path),
            "--seed",
            "42",
            "--private-test-seed",
            secret_seed,
            "--train-per-cell",
            "2",
            "--test-per-cell",
            "2",
        ]
    )
    captured = capsys.readouterr()
    assert secret_seed not in captured.out
    assert secret_seed not in captured.err

    for fname in ("manifest.json", "train.jsonl", "test.jsonl", "private_test.jsonl"):
        text = (tmp_path / fname).read_text(encoding="utf-8")
        assert secret_seed not in text
        assert BENCHMARK_CANARY in text
