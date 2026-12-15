"""Comprehensive tests for yupana_moves: engine, dataset v0.2, evaluator, and viewer."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from yupana_bench.evaluate import parse_moves_answer, run_evaluation
from yupana_bench.export_viewer import export_viewer_data
from yupana_bench.generate import TASKS_V02, generate_dataset
from yupana_bench.models import ModelConfig
from yupana_bench.yupana import (
    MAX_VALUE,
    ROWS,
    VALID_MOVES,
    YupanaBoard,
    YupanaOverflowError,
    apply_move,
    decimal_to_yupana,
    simplify_with_trace,
    simplify_with_trace_steps,
    stack_boards,
    validate_trace,
)


def _all_legal_moves(board: YupanaBoard) -> list[str]:
    """Return all legal 'move@row' strings currently applicable on ``board``."""
    legal: list[str] = []
    for row in ROWS:
        c5, c3, c2, c1 = board.row_counts(row)
        if c2 >= 2:
            legal.append(f"iskay@{row}")
        if c3 >= 2:
            legal.append(f"kimsa@{row}")
        if c5 >= 2 and row != 10000:
            legal.append(f"pisqa@{row}")
        if c1 >= 2:
            legal.append(f"kikin-2@{row}")
        if c1 >= 3:
            legal.append(f"kikin-3@{row}")
        if c1 >= 5:
            legal.append(f"kikin-5@{row}")
        if c1 >= 1 and c2 >= 1:
            legal.append(f"pichana-1-2@{row}")
        if c2 >= 1 and c3 >= 1:
            legal.append(f"pichana-2-3@{row}")
    return legal


@pytest.mark.parametrize(
    ("cells", "move_spec", "expected_changed_count"),
    [
        ({(10, 2): 2}, "iskay@10", 3),
        ({(100, 3): 2}, "kimsa@100", 3),
        ({(10, 5): 2}, "pisqa@10", 2),
        ({(1, 1): 2}, "kikin-2@1", 2),
        ({(1, 1): 3}, "kikin-3@1", 2),
        ({(1, 1): 5}, "kikin-5@1", 2),
        ({(1000, 1): 1, (1000, 2): 1}, "pichana-1-2@1000", 3),
        ({(10000, 2): 1, (10000, 3): 1}, "pichana-2-3@10000", 3),
    ],
)
def test_every_legal_move_preserves_board_value(
    cells: dict[tuple[int, int], int],
    move_spec: str,
    expected_changed_count: int,
) -> None:
    board = YupanaBoard.from_cells(cells)
    before_val = board.to_int()
    after, changed = apply_move(board, move_spec)
    assert after.to_int() == before_val
    assert len(changed) == expected_changed_count


def test_random_legal_walks_always_reach_canonical_form() -> None:
    """Any random sequence of legal moves terminates at the unique canonical form."""
    rng = random.Random(2026)
    for _ in range(150):
        n_add = rng.randint(2, 4)
        rem = MAX_VALUE
        addends = []
        for i in range(n_add):
            upper = rem if i == n_add - 1 else min(rem, MAX_VALUE // n_add)
            val = rng.randint(0, upper)
            addends.append(val)
            rem -= val

        stacked = stack_boards(decimal_to_yupana(a) for a in addends)
        target_val = sum(addends)
        cur = stacked
        chosen_moves: list[str] = []

        while not cur.is_canonical():
            legal = _all_legal_moves(cur)
            assert legal, "Non-canonical board must have at least one legal move"
            mv = rng.choice(legal)
            nxt, _ = apply_move(cur, mv)
            assert nxt.to_int() == target_val
            chosen_moves.append(mv)
            cur = nxt

        assert cur == decimal_to_yupana(target_val)
        val_res = validate_trace(stacked, chosen_moves, has_done=True)
        assert val_res["solved"] is True
        assert val_res["clean_solved"] is True
        assert val_res["extra_moves"] == 0


@pytest.mark.parametrize(
    ("cells", "move_spec", "exc_cls", "msg_sub"),
    [
        ({(10, 2): 1}, "iskay@10", ValueError, "precondition_failed"),
        ({(10, 3): 1}, "kimsa@10", ValueError, "precondition_failed"),
        ({(10, 5): 1}, "pisqa@10", ValueError, "precondition_failed"),
        ({(10000, 5): 2}, "pisqa@10000", YupanaOverflowError, "overflow"),
        ({(1, 1): 1}, "kikin-2@1", ValueError, "precondition_failed"),
        ({(1, 1): 2}, "kikin-3@1", ValueError, "precondition_failed"),
        ({(1, 1): 4}, "kikin-5@1", ValueError, "precondition_failed"),
        ({(1, 1): 1}, "pichana-1-2@1", ValueError, "precondition_failed"),
        ({(1, 2): 1}, "pichana-2-3@1", ValueError, "precondition_failed"),
        ({}, "unknown@10", ValueError, "unparseable"),
        ({}, "iskay@50", ValueError, "unparseable"),
        ({}, "bad_syntax", ValueError, "unparseable"),
    ],
)
def test_illegal_moves_rejected_with_clear_error(
    cells: dict[tuple[int, int], int],
    move_spec: str,
    exc_cls: type[Exception],
    msg_sub: str,
) -> None:
    board = YupanaBoard.from_cells(cells)
    with pytest.raises(exc_cls, match=msg_sub):
        apply_move(board, move_spec)


def test_validate_trace_stops_at_first_illegal_and_counts_extra_moves() -> None:
    # 546 + 433 = 979 requires kimsa@10 then kikin-2@10.
    stacked = decimal_to_yupana(546) + decimal_to_yupana(433)

    # Extra moves after canonical are ignored and counted.
    res_extra = validate_trace(
        stacked, ["kimsa@10", "kikin-2@10", "iskay@1", "pisqa@100"], has_done=True
    )
    assert res_extra["solved"] is True
    assert res_extra["clean_solved"] is False
    assert res_extra["extra_moves"] == 2
    assert res_extra["num_legal_steps"] == 2
    assert len(res_extra["steps"]) == 2

    # Stops immediately on first illegal move.
    res_illegal = validate_trace(
        stacked, ["kimsa@10", "iskay@100", "kikin-2@10"], has_done=True
    )
    assert res_illegal["solved"] is False
    assert res_illegal["error_type"] == "precondition_failed"
    assert res_illegal["first_error_step"] == 2
    assert len(res_illegal["steps"]) == 2
    assert res_illegal["steps"][1]["legal"] is False

    # Stopped early (legal move, but board not canonical yet).
    res_early = validate_trace(stacked, ["kimsa@10"], has_done=True)
    assert res_early["solved"] is False
    assert res_early["error_type"] == "stopped_early"
    assert res_early["first_error_step"] == 2

    # Reference trace steps match validate_trace format.
    ref_steps = simplify_with_trace_steps(stacked)
    assert [f"{s['move']}@{s['row']}" for s in ref_steps] == ["kimsa@10", "kikin-2@10"]
    assert all(s["legal"] is True and s["changed_cells"] for s in ref_steps)


def test_parse_moves_answer_tolerant_formats() -> None:
    text = (
        "Let's reduce row 10:\n"
        "Answer:\n"
        "**1.** `kimsa@10` (2x3 -> 5+1)\n"
        "2) kikin-2 @ 10\n"
        "DONE\n"
        "3. iskay@1\n"
    )
    moves, has_done, mode = parse_moves_answer(text)
    assert moves == ["kimsa@10", "kikin-2@10"]
    assert has_done is True
    assert mode == "answer_block_moves"

    # Zero-move canonical board: DONE immediately.
    moves0, done0, mode0 = parse_moves_answer("Answer:\nDONE")
    assert moves0 == []
    assert done0 is True
    assert mode0 == "answer_block_moves"

    # Unparseable.
    assert parse_moves_answer("No moves at all.") == ([], False, "unparseable")


def test_dataset_v02_preserves_v01_rows_byte_identically(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    manifest = generate_dataset(
        output_dir=tmp_path,
        seed=42,
        profile="v0.2",
        dataset_version="0.2.0",
    )
    assert manifest["tasks"] == list(TASKS_V02)
    assert manifest["few_shot_example_pair_id"] is not None
    assert manifest["few_shot_example_pair_id"].startswith("train-")

    v01_test = [
        json.loads(l)
        for l in (repo_root / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    v02_test = [
        json.loads(l)
        for l in (tmp_path / "test.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(v02_test) == 1200  # 3 difficulties x 4 tasks x 100

    v02_non_moves = [r for r in v02_test if r["task"] != "yupana_moves"]
    assert len(v02_non_moves) == len(v01_test)
    for r1, r2 in zip(v01_test, v02_non_moves):
        r2_norm = dict(r2)
        r2_norm["dataset_version"] = r1["dataset_version"]
        assert r1 == r2_norm

    moves_rows = [r for r in v02_test if r["task"] == "yupana_moves"]
    assert len(moves_rows) == 300
    assert all("Worked example (from train," in r["prompt"] for r in moves_rows)
    assert all("Legal Tawa Pukllay moves" in r["prompt"] for r in moves_rows)


def test_yupana_moves_mock_standard_with_states_interactive_and_viewer(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "v02"
    generate_dataset(
        output_dir=data_dir,
        seed=42,
        train_per_cell=2,
        test_per_cell=4,
        profile="v0.2",
        dataset_version="0.2.0",
    )
    cfg = ModelConfig(
        name="mock-moves",
        provider="mock",
        model_id="mock-moves-v1",
        mock_seed=7,
        mock_accuracy={"yupana_moves": 0.6},
    )

    # 1. Standard mode
    res = run_evaluation(
        dataset_path=data_dir / "test.jsonl",
        configs=[cfg],
        tasks_filter=["yupana_moves"],
        limit=4,
    )
    m = res["models"][0]
    mm = m["yupana_moves_metrics"]
    assert mm["n"] == 12
    assert 0 < mm["solved"] < 12
    assert mm["error_types"]

    # 2. --with-states mode
    res_ws = run_evaluation(
        dataset_path=data_dir / "test.jsonl",
        configs=[cfg],
        tasks_filter=["yupana_moves"],
        limit=2,
        with_states=True,
    )
    assert res_ws["models"][0]["yupana_moves_metrics"]["n"] == 6

    # 3. --interactive mode requires --limit
    with pytest.raises(ValueError, match="requires --limit"):
        run_evaluation(
            dataset_path=data_dir / "test.jsonl",
            configs=[cfg],
            tasks_filter=["yupana_moves"],
            interactive=True,
        )

    res_int = run_evaluation(
        dataset_path=data_dir / "test.jsonl",
        configs=[cfg],
        tasks_filter=["yupana_moves"],
        limit=2,
        interactive=True,
        max_turns=25,
    )
    assert res_int["models"][0]["yupana_moves_metrics"]["n"] == 6
    assert all(
        p["parse_mode"] == "interactive_moves"
        for p in res_int["models"][0]["predictions"]
    )

    # 4. Viewer export includes both reference_trace and model yupana_moves trace with changed_cells.
    pred_jsonl = tmp_path / "preds.jsonl"
    pred_jsonl.write_text(
        "\n".join(
            json.dumps({"model": m["name"], "model_id": m["model_id"], **p})
            for p in m["predictions"]
        )
        + "\n",
        encoding="utf-8",
    )
    viewer_dir = tmp_path / "viewer"
    export_viewer_data(
        test_jsonl_path=data_dir / "test.jsonl",
        predictions_jsonl_path=pred_jsonl,
        output_dir=viewer_dir,
    )
    easy_data = json.loads((viewer_dir / "easy.json").read_text(encoding="utf-8"))
    item0 = easy_data["items"][0]
    assert "board_after" in item0["reference_trace"][0]
    assert "changed_cells" in item0["reference_trace"][0]
    model_moves = item0["models"]["mock-moves-v1"]["yupana_moves"]
    assert "trace" in model_moves
    assert "solved" in model_moves


def test_shortest_solution_length_bfs_optimality() -> None:
    from collections import deque
    from yupana_bench.yupana import VALID_MOVES, shortest_solution_length

    # Canonical boards require 0 moves.
    for val in (0, 42, 99999):
        assert shortest_solution_length(decimal_to_yupana(val)) == 0

    # Cross-check decomposed BFS against full 5-row BFS on small boards.
    def _full_bfs(start: YupanaBoard) -> int:
        if start.is_canonical():
            return 0
        q: deque[tuple[YupanaBoard, int]] = deque([(start, 0)])
        seen = {start.grid}
        while q:
            cur, d = q.popleft()
            for r in (1, 10, 100):
                for m in VALID_MOVES:
                    try:
                        nxt, _ = apply_move(cur, f"{m}@{r}")
                    except (ValueError, YupanaOverflowError):
                        continue
                    if nxt.is_canonical():
                        return d + 1
                    if nxt.grid not in seen:
                        seen.add(nxt.grid)
                        q.append((nxt, d + 1))
        raise AssertionError("No path found")

    for a, b in [(7, 8), (19, 25), (46, 57), (89, 77)]:
        stacked = stack_boards([decimal_to_yupana(a), decimal_to_yupana(b)])
        assert shortest_solution_length(stacked) == _full_bfs(stacked)

    # On random boards, BFS shortest <= greedy reference trace length.
    rng = random.Random(123)
    for _ in range(40):
        a = rng.randint(10, 45000)
        b = rng.randint(10, 45000)
        stacked = stack_boards([decimal_to_yupana(a), decimal_to_yupana(b)])
        _, ref_moves = simplify_with_trace(stacked)
        bfs_len = shortest_solution_length(stacked)
        assert 0 <= bfs_len <= len(ref_moves)


def test_with_states_divergence_and_interactive_3x_cap_and_metrics() -> None:
    from yupana_bench.evaluate import (
        evaluate_model_on_rows,
        parse_moves_with_states_answer,
    )
    from yupana_bench.models import BaseModel, ModelResponse

    # Stacked board for 17 + 16 = 33:
    # row 10: (0,0,0,2)  -> kikin-2@10 gives (0,0,1,0)
    # row 1:  (2,0,1,1)  -> pisqa@1 gives row 10 (0,0,0,3), row 1 (0,0,1,1)
    stacked = stack_boards([decimal_to_yupana(17), decimal_to_yupana(16)])
    _, ref_moves = simplify_with_trace(stacked)
    ref_len = len(ref_moves)

    # Scripted model writes a WRONG board after legal step 1, then an illegal move at step 2.
    wrong_board = decimal_to_yupana(99).to_ascii()
    ws_reply = (
        "Answer:\n"
        f"1. {ref_moves[0].move}@{ref_moves[0].row}\n"
        f"{wrong_board}\n"
        "2. pisqa@1000\n"
        "DONE\n"
    )
    items, has_done, mode = parse_moves_with_states_answer(ws_reply)
    assert has_done is True
    assert mode == "answer_block_moves_with_states"
    assert len(items) == 2
    assert items[0][1] == decimal_to_yupana(99)

    class _ScriptedModel(BaseModel):
        def __init__(self, responses: list[str]) -> None:
            super().__init__(ModelConfig(name="scripted", provider="mock", model_id="scripted"))
            self._responses = list(responses)
            self._idx = 0

        def generate(self, prompt: str) -> ModelResponse:
            txt = self._responses[min(self._idx, len(self._responses) - 1)]
            self._idx += 1
            return ModelResponse(text=txt, finish_reason="stop", input_tokens=10, output_tokens=5)

    row = {
        "id": "test-yupana_moves-easy-9999",
        "pair_id": "test-easy-9999",
        "task": "yupana_moves",
        "representation": "yupana",
        "serialization": "ascii_table_counts",
        "difficulty": "easy",
        "addends": [17, 16],
        "answer": 33,
        "carries": 1,
        "prompt": "simplify",
    }

    res_ws = evaluate_model_on_rows(_ScriptedModel([ws_reply]), [row], with_states=True)
    pred = res_ws["predictions"][0]
    mm = res_ws["yupana_moves_metrics"]
    assert pred["state_divergence_step"] == 1
    assert pred["first_illegal_step"] == 2
    assert pred["first_error_step"] == 2
    assert pred["normalized_first_error_step"] == round(2 / ref_len, 4)
    assert 0.0 <= pred["progress"] <= 1.0
    assert 0.0 <= pred["rows_canonical_fraction"] <= 1.0
    assert mm["first_error_step_n"] == 1
    assert mm["state_divergence_n"] == 1
    assert mm["diverged_before_illegal_n"] == 1
    assert mm["mean_progress"] is not None

    # Interactive mode: strict 3 * ref_len cap and illegal_rate_per_move
    # Turn 1 legal, turn 2 illegal -> 1 illegal out of 2 attempted moves = 0.5
    int_model = _ScriptedModel([f"{ref_moves[0].move}@{ref_moves[0].row}", "pisqa@1000"])
    res_int = evaluate_model_on_rows(int_model, [row], interactive=True)
    p_int = res_int["predictions"][0]
    mm_int = res_int["yupana_moves_metrics"]
    assert p_int["max_turns_allowed"] == max(1, 3 * ref_len)
    assert p_int["attempted_moves"] == 2
    assert p_int["illegal_moves"] == 1
    assert mm_int["illegal_rate_per_move"] == 0.5
    assert mm_int["solved"] == 0
