"""Tests for export_viewer.py and exported public viewer_data JSON integrity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from yupana_bench.export_viewer import DIFFICULTY_ORDER, export_viewer_data
from yupana_bench.yupana import COLUMNS, ROWS, YupanaBoard, decimal_to_yupana


def _viewer_board_value(grid: list[list[int]]) -> int:
    """Exact same arithmetic the JS SVG renderer uses to compute a board's decimal value."""
    assert len(grid) == len(ROWS)
    total = 0
    for r_idx, row_val in enumerate(ROWS):
        assert len(grid[r_idx]) == len(COLUMNS)
        for c_idx, col_val in enumerate(COLUMNS):
            cnt = grid[r_idx][c_idx]
            assert isinstance(cnt, int) and not isinstance(cnt, bool) and cnt >= 0
            total += cnt * row_val * col_val
    return total


def _grid_to_board(grid: list[list[int]]) -> YupanaBoard:
    return YupanaBoard(tuple(tuple(r) for r in grid))  # type: ignore[arg-type]


def test_exported_viewer_data_all_boards_match_to_int(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    summary = export_viewer_data(
        test_jsonl_path=repo_root / "data" / "test.jsonl",
        predictions_jsonl_path=repo_root / "leaderboard" / "v0.1" / "predictions_public_test.jsonl",
        output_dir=tmp_path,
    )

    assert summary["split"] == "test"
    total_pairs = 0
    total_boards_checked = 0

    for diff in DIFFICULTY_ORDER:
        payload = json.loads((tmp_path / f"{diff}.json").read_text(encoding="utf-8"))
        assert payload["difficulty"] == diff
        assert payload["rows"] == list(ROWS)
        assert payload["columns"] == list(COLUMNS)
        items = payload["items"]
        assert len(items) == 100
        total_pairs += len(items)

        for item in items:
            assert item["pair_id"].startswith(f"test-{diff}-")
            assert sum(item["addends"]) == item["answer"]

            # 1. Every addend board matches its addend via both viewer formula and YupanaBoard.to_int().
            assert len(item["addend_boards"]) == len(item["addends"])
            for addend, grid in zip(item["addends"], item["addend_boards"]):
                board = _grid_to_board(grid)
                assert _viewer_board_value(grid) == board.to_int() == addend
                assert board.is_canonical()
                total_boards_checked += 1

            # 2. Stacked board equals sum(addends).
            stacked_board = _grid_to_board(item["stacked_board"])
            assert _viewer_board_value(item["stacked_board"]) == stacked_board.to_int() == item["answer"]
            total_boards_checked += 1

            # 3. Canonical answer board equals decimal_to_yupana(answer).
            ans_board = _grid_to_board(item["answer_board"])
            assert _viewer_board_value(item["answer_board"]) == ans_board.to_int() == item["answer"]
            assert ans_board == decimal_to_yupana(item["answer"])
            assert ans_board.is_canonical()
            total_boards_checked += 1

            # 4. Reference trace preserves value at every step and terminates at canonical answer board.
            trace = item["reference_trace"]
            assert len(trace) >= 1
            assert trace[0]["board"] == item["stacked_board"]
            assert trace[-1]["board"] == item["answer_board"]
            for step in trace:
                sb = _grid_to_board(step["board"])
                assert _viewer_board_value(step["board"]) == sb.to_int() == item["answer"]
                total_boards_checked += 1

            # 5. Every non-null model parsed_board matches board.to_int() == parsed_value.
            for model_tasks in item["models"].values():
                simp = model_tasks.get("yupana_simplify")
                if simp and simp.get("parsed_board") is not None:
                    mb = _grid_to_board(simp["parsed_board"])
                    assert _viewer_board_value(simp["parsed_board"]) == mb.to_int() == simp["parsed_value"]
                    total_boards_checked += 1

    assert total_pairs == 300
    assert total_boards_checked > 2000


def test_export_viewer_rejects_private_test_rows(tmp_path: Path) -> None:
    fake_private = tmp_path / "private.jsonl"
    fake_private.write_text(
        json.dumps({"split": "private_test", "pair_id": "private_test-easy-0000"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="only accepts public 'test'"):
        export_viewer_data(
            test_jsonl_path=fake_private,
            predictions_jsonl_path=tmp_path / "missing.jsonl",
            output_dir=tmp_path / "out",
        )
