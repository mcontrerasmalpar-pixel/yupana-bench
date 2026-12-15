"""Export lazy-loaded Replay viewer JSON files for the yupana-bench Static Space.

Reads ONLY the public test split (``data/test.jsonl``) and public predictions
(``leaderboard/v0.1/predictions_public_test.jsonl``) and writes:
    space/viewer_data/easy.json
    space/viewer_data/medium.json
    space/viewer_data/hard.json
    space/viewer_data/index.json

Never reads or exports any ``private_test`` data.

CLI usage:
    python -m yupana_bench.export_viewer
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from yupana_bench.evaluate import carries_bin
from yupana_bench.yupana import (
    COLUMNS,
    ROWS,
    YupanaBoard,
    decimal_to_yupana,
    shortest_solution_length,
    simplify_with_trace,
    simplify_with_trace_steps,
    stack_boards,
)

DIFFICULTY_ORDER: tuple[str, ...] = ("easy", "medium", "hard")


def _grid_to_list(board: YupanaBoard) -> list[list[int]]:
    return [list(row) for row in board.grid]


def _classify_model_status(pred: dict[str, Any]) -> str:
    """Map a prediction record to one of the 6 Replay taxonomy statuses:
    ``correct | wrong_value | not_canonical | parse_failure | truncated | content_filter``.
    """
    status = pred.get("status")
    finish = str(pred.get("finish_reason") or "").lower()
    pm = str(pred.get("parse_mode") or "").lower()

    if status == "correct":
        return "correct"
    if status == "truncated" or finish in ("length", "max_tokens"):
        return "truncated"
    if status == "api_error" or finish == "content_filter":
        return "content_filter"
    if pm == "unparseable":
        return "parse_failure"
    if pred.get("task") == "yupana_simplify" and pred.get("value_correct") is True:
        return "not_canonical"
    return "wrong_value"


def _build_reference_trace(stacked: YupanaBoard) -> list[dict[str, Any]]:
    """Build step-by-step reference trace starting from ``stacked`` using Tawa Pukllay moves.

    Uses ``simplify_with_trace_steps`` so each step includes ``n``, ``move``, ``row``,
    ``legal``, ``board_after`` (also aliased as ``board``), ``changed_cells``, and ``error``.
    """
    _, raw_moves = simplify_with_trace(stacked)
    desc_by_idx = {i: m.description for i, m in enumerate(raw_moves, start=1)}
    move_steps = simplify_with_trace_steps(stacked)

    start_grid = _grid_to_list(stacked)
    steps: list[dict[str, Any]] = [
        {
            "n": 0,
            "step": 0,
            "move": "start",
            "row": None,
            "legal": True,
            "description": "Stacked addends (unsimplified)",
            "board": start_grid,
            "board_after": start_grid,
            "changed_cells": [],
            "error": None,
        }
    ]
    for st in move_steps:
        n = int(st["n"])  # type: ignore[arg-type]
        steps.append(
            {
                "n": n,
                "step": n,
                "move": st["move"],
                "row": st["row"],
                "legal": st["legal"],
                "description": desc_by_idx.get(n, ""),
                "board": st["board_after"],
                "board_after": st["board_after"],
                "changed_cells": st["changed_cells"],
                "error": st["error"],
            }
        )
    return steps


def export_viewer_data(
    *,
    test_jsonl_path: str | Path = Path("data/test.jsonl"),
    predictions_jsonl_path: str | Path = Path("leaderboard/v0.1/predictions_public_test.jsonl"),
    output_dir: str | Path = Path("space/viewer_data"),
) -> dict[str, Any]:
    """Export per-difficulty Replay viewer JSON files from public test data only."""
    test_path = Path(test_jsonl_path)
    pred_path = Path(predictions_jsonl_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_rows = [
        json.loads(line)
        for line in test_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if any(r.get("split") != "test" for r in test_rows):
        raise ValueError("export_viewer_data only accepts public 'test' split rows")

    # Group public test rows by pair_id.
    pairs_meta: dict[str, dict[str, Any]] = {}
    for r in test_rows:
        pid = r["pair_id"]
        if pid not in pairs_meta:
            pairs_meta[pid] = {
                "pair_id": pid,
                "difficulty": r["difficulty"],
                "difficulty_spec": r["difficulty_spec"],
                "addends": r["addends"],
                "answer": r["answer"],
                "carries": r["carries"],
                "carry_sum": r.get("carry_sum"),
                "carries_bin": carries_bin(r["carries"]),
            }

    # Index public predictions by (pair_id, task, model_id).
    preds_by_pair: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    models_seen: list[dict[str, str]] = []
    seen_model_ids: set[str] = set()

    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            p = json.loads(line)
            pid = p.get("pair_id")
            if pid not in pairs_meta:
                continue
            mid = p.get("model_id") or p.get("model") or "unknown"
            mname = p.get("model") or mid
            if mid not in seen_model_ids:
                seen_model_ids.add(mid)
                models_seen.append({"name": mname, "model_id": mid})
            preds_by_pair[pid][p["task"]][mid] = p

    # Build per-difficulty payloads.
    by_diff: dict[str, list[dict[str, Any]]] = {d: [] for d in DIFFICULTY_ORDER}
    for pid in sorted(pairs_meta):
        meta = pairs_meta[pid]
        addend_boards = [decimal_to_yupana(a) for a in meta["addends"]]
        stacked = stack_boards(addend_boards)
        canonical_ans = decimal_to_yupana(meta["answer"])
        trace = _build_reference_trace(stacked)

        models_payload: dict[str, dict[str, Any]] = {}
        for m_info in models_seen:
            mid = m_info["model_id"]
            task_entries: dict[str, Any] = {}
            for task in (
                "yupana_simplify",
                "yupana_to_decimal",
                "decimal_to_decimal",
                "yupana_moves",
            ):
                p = preds_by_pair[pid].get(task, {}).get(mid)
                if not p:
                    continue
                tax_status = _classify_model_status(p)
                parsed_board = p.get("parsed_board")
                if (
                    parsed_board is None
                    and task == "yupana_simplify"
                    and tax_status == "correct"
                ):
                    parsed_board = _grid_to_list(canonical_ans)

                in_tok = p.get("input_tokens") or 0
                out_tok = p.get("output_tokens") or 0
                entry: dict[str, Any] = {
                    "status": tax_status,
                    "parsed_value": p.get("predicted"),
                    "parse_mode": p.get("parse_mode"),
                    "finish_reason": p.get("finish_reason"),
                    "tokens": {
                        "input": in_tok,
                        "output": out_tok,
                        "total": in_tok + out_tok,
                    },
                    "raw_response": p.get("raw_response"),
                }
                if task == "yupana_simplify":
                    entry["parsed_board"] = parsed_board
                if task == "yupana_moves":
                    entry["solved"] = p.get("status") == "correct"
                    entry["error_type"] = p.get("move_error_type")
                    entry["first_error_step"] = p.get("first_error_step")
                    entry["normalized_first_error_step"] = p.get("normalized_first_error_step")
                    entry["extra_moves"] = p.get("extra_moves", 0)
                    entry["num_legal_steps"] = p.get("num_legal_steps", 0)
                    entry["reference_num_steps"] = p.get("reference_num_steps")
                    entry["bfs_shortest_steps"] = p.get("bfs_shortest_steps")
                    entry["steps_vs_reference"] = p.get("steps_vs_reference")
                    entry["steps_vs_bfs_shortest"] = p.get("steps_vs_bfs_shortest")
                    entry["progress"] = p.get("progress")
                    entry["rows_canonical_fraction"] = p.get("rows_canonical_fraction")
                    entry["trace"] = p.get("move_trace", [])
                    entry["parsed_board"] = parsed_board
                if p.get("error"):
                    entry["error"] = p["error"]
                task_entries[task] = entry
            models_payload[mid] = task_entries

        item: dict[str, Any] = {
            **meta,
            "addend_boards": [_grid_to_list(b) for b in addend_boards],
            "stacked_board": _grid_to_list(stacked),
            "answer_board": _grid_to_list(canonical_ans),
            "bfs_shortest_steps": shortest_solution_length(stacked),
            "reference_trace": trace,
            "models": models_payload,
        }
        by_diff[meta["difficulty"]].append(item)

    files_written: dict[str, dict[str, int]] = {}
    total_bytes = 0
    for diff in DIFFICULTY_ORDER:
        payload = {
            "difficulty": diff,
            "rows": list(ROWS),
            "columns": list(COLUMNS),
            "models": models_seen,
            "items": by_diff[diff],
        }
        raw = (
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        dest = out_dir / f"{diff}.json"
        dest.write_bytes(raw)
        files_written[f"{diff}.json"] = {"pairs": len(by_diff[diff]), "bytes": len(raw)}
        total_bytes += len(raw)

    index_payload = {
        "split": "test",
        "models": models_seen,
        "difficulties": list(DIFFICULTY_ORDER),
        "files": files_written,
        "total_bytes": total_bytes,
    }
    idx_raw = (json.dumps(index_payload, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    (out_dir / "index.json").write_bytes(idx_raw)
    index_payload["index_bytes"] = len(idx_raw)
    index_payload["total_bytes_with_index"] = total_bytes + len(idx_raw)
    return index_payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export lazy-loaded Replay viewer JSON data (public test only)."
    )
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument(
        "--predictions-jsonl",
        type=Path,
        default=Path("leaderboard/v0.1/predictions_public_test.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("space/viewer_data"))
    args = parser.parse_args(argv)
    summary = export_viewer_data(
        test_jsonl_path=args.test_jsonl,
        predictions_jsonl_path=args.predictions_jsonl,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
