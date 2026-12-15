"""Evaluation harness for yupana-bench.

Evaluates one or more models on a JSONL split, parses answers robustly, tracks
truncation separately from wrong answers, computes 95% Wilson confidence
intervals across difficulty/task/representation/carry-bin slices, performs
paired McNemar-style analysis by ``pair_id``, and writes ``results.json``.

CLI usage:
    # Dry run (no API calls, no API keys required):
    python -m yupana_bench.evaluate --dataset data/test.jsonl --model openai:gpt-4o-mini --dry-run

    # End-to-end test with MockModel (zero API cost):
    python -m yupana_bench.evaluate --dataset data/test.jsonl --mock --limit 20 --output results/mock_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from yupana_bench.generate import carry_column_positions
from yupana_bench.models import BaseModel, ModelConfig, build_model
from yupana_bench.yupana import (
    DEFAULT_SERIALIZATION,
    ROWS,
    YupanaBoard,
    YupanaOverflowError,
    apply_move,
    decimal_to_yupana,
    parse_ascii_table,
    parse_move_spec,
    shortest_solution_length,
    simplify_with_trace,
    stack_boards,
    validate_trace,
)

_WILSON_Z_95 = 1.959963984540054
_ANSWER_LINE_RE = re.compile(
    r"(?:\*\*|`)?\bAnswer\s*:?(?:\*\*|`)?\s*([^\n]+)",
    re.IGNORECASE,
)
_ANSWER_BLOCK_RE = re.compile(r"(?:\*\*|`)?\bAnswer\s*:?(?:\*\*|`)?", re.IGNORECASE)
_ASCII_NUM_RE = re.compile(r"[0-9][0-9,]*")
_MOVE_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*|__)?(?:\d+\s*[.):\-]\s*)?(?:\*\*|__)?\s*(?:`|\*\*|__)?\s*([a-z0-9-]+\s*@\s*[0-9]+)",
    re.IGNORECASE,
)
_DONE_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*|__)?(?:\d+\s*[.):\-]\s*)?(?:\*\*|__)?\s*(?:`|\*\*|__)?\s*DONE\b",
    re.IGNORECASE,
)

CARRY_BINS: tuple[str, ...] = ("0-1", "2", "3", "4+")

# Fallback reference pricing range (USD per 1M tokens) for --dry-run when model
# pricing is not explicitly provided: [budget model, frontier model].
_DEFAULT_INPUT_PRICE_RANGE = (0.15, 15.00)
_DEFAULT_OUTPUT_PRICE_RANGE = (0.60, 60.00)


def carries_bin(carries: int) -> str:
    """Map an integer carry count to its reporting bin: ``0-1``, ``2``, ``3``, ``4+``."""
    if carries <= 1:
        return "0-1"
    if carries == 2:
        return "2"
    if carries == 3:
        return "3"
    return "4+"


def wilson_ci(
    k: int, n: int, z: float = _WILSON_Z_95
) -> tuple[float | None, float | None]:
    """Compute the 95% Wilson score confidence interval for ``k`` successes in ``n`` trials."""
    if n <= 0:
        return None, None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    return round(lo, 6), round(hi, 6)


def mcnemar_exact_p(n01: int, n10: int) -> float:
    """Exact two-sided binomial p-value for McNemar's test on discordant pairs."""
    total = n01 + n10
    if total == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(total, i) for i in range(k + 1)) / (2**total)
    return round(min(1.0, 2.0 * tail), 6)


def cluster_bootstrap_overall_ci(
    records: Sequence[dict[str, Any]],
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float | None, float | None]:
    """95% percentile cluster-bootstrap CI for overall macro-average accuracy,
    resampling ``pair_id`` clusters with replacement.
    """
    if not records:
        return None, None

    tasks = sorted({r["task"] for r in records})
    if not tasks:
        return None, None
    task_to_idx = {t: i for i, t in enumerate(tasks)}
    n_tasks = len(tasks)

    # Group records by pair_id (falling back to row id if pair_id is absent).
    clusters_map: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in records:
        cid = r.get("pair_id") or r["id"]
        t_idx = task_to_idx[r["task"]]
        correct = 1 if r["status"] == "correct" else 0
        clusters_map[cid].append((t_idx, correct))

    # Fast path: when every cluster has 1 item per task, macro-average == mean of cluster means.
    cluster_keys = sorted(clusters_map)
    n_clusters = len(cluster_keys)
    uniform_clusters = all(len(clusters_map[k]) == n_tasks for k in cluster_keys)

    rng = random.Random(seed)
    boot_stats: list[float] = []

    if uniform_clusters:
        cluster_means = [
            sum(c for _, c in clusters_map[k]) / n_tasks for k in cluster_keys
        ]
        for _ in range(n_resamples):
            total = 0.0
            for _ in range(n_clusters):
                total += cluster_means[rng.randrange(n_clusters)]
            boot_stats.append(total / n_clusters)
    else:
        cluster_list = [clusters_map[k] for k in cluster_keys]
        for _ in range(n_resamples):
            t_corr = [0] * n_tasks
            t_tot = [0] * n_tasks
            for _ in range(n_clusters):
                for t_idx, c in cluster_list[rng.randrange(n_clusters)]:
                    t_corr[t_idx] += c
                    t_tot[t_idx] += 1
            valid = [t_corr[i] / t_tot[i] for i in range(n_tasks) if t_tot[i] > 0]
            if valid:
                boot_stats.append(sum(valid) / len(valid))

    if not boot_stats:
        return None, None
    boot_stats.sort()
    lo_idx = int(0.025 * (len(boot_stats) - 1))
    hi_idx = int(0.975 * (len(boot_stats) - 1))
    return round(boot_stats[lo_idx], 6), round(boot_stats[hi_idx], 6)


def parse_integer_answer(text: str) -> tuple[int | None, str]:
    """Extract an integer answer, prioritizing the last ``Answer:`` line with fallback."""
    if not text:
        return None, "unparseable"

    matches = list(_ANSWER_LINE_RE.finditer(text))
    for match in reversed(matches):
        tail = match.group(1)
        nums = _ASCII_NUM_RE.findall(tail)
        if nums:
            return int(nums[0].replace(",", "")), "answer_line"

    all_nums = _ASCII_NUM_RE.findall(text)
    if all_nums:
        return int(all_nums[-1].replace(",", "")), "fallback_last_int"

    return None, "unparseable"


def parse_yupana_answer(
    text: str, serialization: str = DEFAULT_SERIALIZATION
) -> tuple[YupanaBoard | None, str]:
    """Extract a yupana board from the ``Answer:`` block, falling back to full text."""
    if not text:
        return None, "unparseable"

    markers = list(_ANSWER_BLOCK_RE.finditer(text))
    if markers:
        after = text[markers[-1].end() :]
        try:
            board, mode = parse_ascii_table(
                after, serialization=serialization, strict=False
            )
            return board, f"answer_block_{mode}"
        except ValueError:
            pass

    try:
        board, mode = parse_ascii_table(text, serialization=serialization, strict=False)
        return board, f"fallback_{mode}"
    except ValueError:
        return None, "unparseable"


def _extract_moves_from_block(block: str) -> tuple[list[str], bool]:
    """Extract ``'move@row'`` lines and ``DONE`` flag from a text block."""
    moves: list[str] = []
    has_done = False
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _DONE_LINE_RE.match(line):
            has_done = True
            break
        m = _MOVE_LINE_RE.match(line)
        if m:
            moves.append(re.sub(r"\s+", "", m.group(1)).lower())
    return moves, has_done


def parse_moves_answer(text: str) -> tuple[list[str], bool, str]:
    """Parse a ``yupana_moves`` response into ``(moves, has_done, parse_mode)``.

    Tolerant of numbering (``1.``, ``2)``), bullets, markdown bold/backticks,
    and interleaved board states (``--with-states``).
    """
    if not text:
        return [], False, "unparseable"

    markers = list(_ANSWER_BLOCK_RE.finditer(text))
    if markers:
        after = text[markers[-1].end() :]
        moves, has_done = _extract_moves_from_block(after)
        if moves or has_done:
            return moves, has_done, "answer_block_moves"

    moves, has_done = _extract_moves_from_block(text)
    if moves or has_done:
        return moves, has_done, "fallback_moves"

    return [], False, "unparseable"


def _extract_moves_and_states_from_block(
    block: str, serialization: str
) -> tuple[list[tuple[str, YupanaBoard | None]], bool]:
    """Extract ``(move_str, optional_board_after)`` pairs from a ``--with-states`` block."""
    items: list[tuple[str, YupanaBoard | None]] = []
    has_done = False
    cur_move: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        nonlocal cur_move, buf
        if cur_move is None:
            return
        board: YupanaBoard | None = None
        if buf:
            try:
                board, _ = parse_ascii_table(
                    "\n".join(buf), serialization=serialization, strict=False
                )
            except ValueError:
                board = None
        items.append((cur_move, board))
        cur_move = None
        buf = []

    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _DONE_LINE_RE.match(line):
            _flush()
            has_done = True
            break
        m = _MOVE_LINE_RE.match(line)
        if m:
            _flush()
            cur_move = re.sub(r"\s+", "", m.group(1)).lower()
        elif cur_move is not None:
            buf.append(raw_line)
    _flush()
    return items, has_done


def parse_moves_with_states_answer(
    text: str, serialization: str = DEFAULT_SERIALIZATION
) -> tuple[list[tuple[str, YupanaBoard | None]], bool, str]:
    """Parse a ``--with-states`` response into ``([(move, board_or_None), ...], has_done, mode)``."""
    if not text:
        return [], False, "unparseable"

    markers = list(_ANSWER_BLOCK_RE.finditer(text))
    if markers:
        after = text[markers[-1].end() :]
        items, has_done = _extract_moves_and_states_from_block(after, serialization)
        if items or has_done:
            return items, has_done, "answer_block_moves_with_states"

    items, has_done = _extract_moves_and_states_from_block(text, serialization)
    if items or has_done:
        return items, has_done, "fallback_moves_with_states"

    return [], False, "unparseable"


def _compute_progress_metrics(
    stacked: YupanaBoard,
    final_grid: Sequence[Sequence[int]],
    target: YupanaBoard,
) -> tuple[float, float]:
    """Return ``(l1_progress, rows_canonical_fraction)`` for a ``yupana_moves`` trace.

    ``l1_progress`` is ``max(0.0, 1.0 - L1(final, target) / L1(stacked, target))``.
    ``rows_canonical_fraction`` is the fraction of the 5 rows matching ``target``.
    """
    l1_init = sum(
        abs(stacked.grid[r][c] - target.grid[r][c]) for r in range(5) for c in range(4)
    )
    l1_final = sum(
        abs(final_grid[r][c] - target.grid[r][c]) for r in range(5) for c in range(4)
    )
    if l1_init == 0:
        progress = 1.0 if l1_final == 0 else 0.0
    else:
        progress = max(0.0, round(1.0 - (l1_final / l1_init), 6))
    rows_canon = sum(
        1 for r in range(5) if tuple(final_grid[r]) == target.grid[r]
    ) / 5.0
    return progress, round(rows_canon, 6)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load records from a JSONL file."""
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def apply_limit(rows: Sequence[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """Limit dataset to ``limit`` examples per ``(difficulty, task)`` cell,
    preserving complete ``pair_id`` triples across all tasks.
    """
    if limit is None:
        return list(rows)
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")

    kept_pairs_by_diff: dict[str, list[str]] = defaultdict(list)
    kept_pair_sets: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        diff = row["difficulty"]
        pair_id = row.get("pair_id", row["id"])
        if pair_id not in kept_pair_sets[diff] and len(kept_pairs_by_diff[diff]) < limit:
            kept_pairs_by_diff[diff].append(pair_id)
            kept_pair_sets[diff].add(pair_id)

    allowed_pairs = {pid for pairs in kept_pair_sets.values() for pid in pairs}
    return [row for row in rows if row.get("pair_id", row["id"]) in allowed_pairs]


def summarize_slice(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute headline accuracy (counting truncated/api_error as failures),
    completed-only accuracy, and 95% Wilson CIs for a slice.
    """
    n = len(records)
    n_truncated = sum(1 for r in records if r["status"] == "truncated")
    n_api_error = sum(1 for r in records if r["status"] == "api_error")
    n_completed = n - n_truncated - n_api_error
    n_correct = sum(1 for r in records if r["status"] == "correct")
    n_wrong = sum(1 for r in records if r["status"] == "wrong")
    n_parse_error = sum(
        1 for r in records if r["status"] == "wrong" and r["parse_mode"] == "unparseable"
    )
    # Headline accuracy counts truncated and API/safety-refusal calls as failures.
    accuracy = round(n_correct / n, 6) if n > 0 else None
    ci_lo, ci_hi = wilson_ci(n_correct, n)
    completed_accuracy = round(n_correct / n_completed, 6) if n_completed > 0 else None
    comp_lo, comp_hi = wilson_ci(n_correct, n_completed)
    return {
        "n": n,
        "n_completed": n_completed,
        "n_correct": n_correct,
        "n_wrong": n_wrong,
        "n_truncated": n_truncated,
        "n_api_error": n_api_error,
        "n_parse_error": n_parse_error,
        "truncated_rate": round(n_truncated / n, 6) if n > 0 else None,
        "api_error_rate": round(n_api_error / n, 6) if n > 0 else None,
        "accuracy": accuracy,
        "ci_95": [ci_lo, ci_hi],
        "completed_accuracy": completed_accuracy,
        "completed_ci_95": [comp_lo, comp_hi],
    }


def compute_yupana_simplify_taxonomy(
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute detailed failure taxonomy and parse-mode counts for ``yupana_simplify``."""
    simp = [r for r in records if r["task"] == "yupana_simplify"]
    counts = {
        "n": len(simp),
        "correct": 0,
        "wrong_value": 0,
        "right_value_not_canonical": 0,
        "parse_failure": 0,
        "truncated": 0,
        "api_error": 0,
    }
    parse_modes: Counter[str] = Counter()
    strict_count = 0
    lenient_count = 0

    for r in simp:
        pm = r.get("parse_mode", "unknown")
        parse_modes[pm] += 1
        if "strict" in pm:
            strict_count += 1
        elif "lenient" in pm:
            lenient_count += 1

        if r["status"] == "correct":
            counts["correct"] += 1
        elif r["status"] == "truncated":
            counts["truncated"] += 1
        elif r["status"] == "api_error":
            counts["api_error"] += 1
        elif pm == "unparseable":
            counts["parse_failure"] += 1
        elif r.get("value_correct") is True:
            counts["right_value_not_canonical"] += 1
        else:
            counts["wrong_value"] += 1

    return {
        **counts,
        "parse_strict": strict_count,
        "parse_lenient": lenient_count,
        "parse_modes": dict(sorted(parse_modes.items())),
    }


def compute_yupana_moves_metrics(
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute aggregate metrics for ``yupana_moves`` calls."""
    move_recs = [r for r in records if r["task"] == "yupana_moves"]
    n = len(move_recs)
    if n == 0:
        return {}

    n_solved = sum(1 for r in move_recs if r["status"] == "correct")
    n_clean = sum(
        1 for r in move_recs if r["status"] == "correct" and (r.get("extra_moves") or 0) == 0
    )
    error_counts: Counter[str] = Counter()
    first_err_steps: list[int] = []
    norm_first_err_steps: list[float] = []
    first_illegal_steps: list[int] = []
    state_div_steps: list[int] = []
    diverged_before_illegal_n = 0
    step_deltas: list[int] = []
    step_ratios: list[float] = []
    bfs_deltas: list[int] = []
    bfs_ratios: list[float] = []
    progress_vals: list[float] = []
    rows_canon_vals: list[float] = []
    total_extra = 0
    total_attempted_moves = 0
    total_illegal_moves = 0

    for r in move_recs:
        total_extra += int(r.get("extra_moves") or 0)
        if r.get("progress") is not None:
            progress_vals.append(float(r["progress"]))
        if r.get("rows_canonical_fraction") is not None:
            rows_canon_vals.append(float(r["rows_canonical_fraction"]))
        if r.get("attempted_moves") is not None:
            total_attempted_moves += int(r["attempted_moves"])
        if r.get("illegal_moves") is not None:
            total_illegal_moves += int(r["illegal_moves"])

        sd = r.get("state_divergence_step")
        fi = r.get("first_illegal_step")
        if sd is not None:
            state_div_steps.append(int(sd))
        if fi is not None:
            first_illegal_steps.append(int(fi))
        if sd is not None and fi is not None and int(sd) < int(fi):
            diverged_before_illegal_n += 1

        if r["status"] == "truncated":
            error_counts["truncated"] += 1
        elif r["status"] == "api_error":
            error_counts["api_error"] += 1
        elif r["status"] != "correct":
            etype = r.get("move_error_type") or "unparseable"
            error_counts[etype] += 1
            if r.get("first_error_step") is not None:
                first_err_steps.append(int(r["first_error_step"]))
            if r.get("normalized_first_error_step") is not None:
                norm_first_err_steps.append(float(r["normalized_first_error_step"]))
        else:
            ref_n = r.get("reference_num_steps")
            bfs_n = r.get("bfs_shortest_steps")
            got_n = r.get("num_legal_steps")
            if ref_n is not None and got_n is not None:
                step_deltas.append(got_n - ref_n)
                if ref_n > 0:
                    step_ratios.append(got_n / ref_n)
            if bfs_n is not None and got_n is not None:
                bfs_deltas.append(got_n - bfs_n)
                if bfs_n > 0:
                    bfs_ratios.append(got_n / bfs_n)

    lo, hi = wilson_ci(n_solved, n)
    c_lo, c_hi = wilson_ci(n_clean, n)
    return {
        "n": n,
        "solved": n_solved,
        "solved_rate": round(n_solved / n, 6),
        "solved_ci_95": [lo, hi],
        "clean_solved": n_clean,
        "clean_solved_rate": round(n_clean / n, 6),
        "clean_solved_ci_95": [c_lo, c_hi],
        "first_error_step_n": len(first_err_steps),
        "avg_first_error_step": (
            round(statistics.mean(first_err_steps), 3) if first_err_steps else None
        ),
        "normalized_first_error_step_n": len(norm_first_err_steps),
        "avg_normalized_first_error_step": (
            round(statistics.mean(norm_first_err_steps), 4)
            if norm_first_err_steps
            else None
        ),
        "first_illegal_step_n": len(first_illegal_steps),
        "avg_first_illegal_step": (
            round(statistics.mean(first_illegal_steps), 3)
            if first_illegal_steps
            else None
        ),
        "state_divergence_n": len(state_div_steps),
        "avg_state_divergence_step": (
            round(statistics.mean(state_div_steps), 3) if state_div_steps else None
        ),
        "diverged_before_illegal_n": diverged_before_illegal_n,
        "error_types": dict(sorted(error_counts.items())),
        "total_extra_moves": total_extra,
        "total_attempted_moves": total_attempted_moves,
        "total_illegal_moves": total_illegal_moves,
        "illegal_rate_per_move": (
            round(total_illegal_moves / total_attempted_moves, 6)
            if total_attempted_moves > 0
            else None
        ),
        "mean_progress": (
            round(statistics.mean(progress_vals), 4) if progress_vals else None
        ),
        "mean_rows_canonical_fraction": (
            round(statistics.mean(rows_canon_vals), 4) if rows_canon_vals else None
        ),
        "mean_steps_minus_bfs_shortest": (
            round(statistics.mean(bfs_deltas), 3) if bfs_deltas else None
        ),
        "mean_steps_ratio_vs_bfs_shortest": (
            round(statistics.mean(bfs_ratios), 4) if bfs_ratios else None
        ),
        "mean_steps_minus_reference": (
            round(statistics.mean(step_deltas), 3) if step_deltas else None
        ),
        "mean_steps_ratio_vs_reference": (
            round(statistics.mean(step_ratios), 4) if step_ratios else None
        ),
    }


def compute_error_analysis(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute error analysis by base-10 carry column and by 5x4 board row."""
    # 1. Accuracy by carry column position (1, 10, 100, 1000, 10000).
    by_carry_col_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        cols = rec.get("carry_columns")
        if cols is None and rec.get("addends"):
            cols = carry_column_positions(rec["addends"])
        if cols:
            for place in cols:
                by_carry_col_recs[str(place)].append(rec)

    by_carry_column = {
        str(place): summarize_slice(by_carry_col_recs[str(place)])
        for place in (1, 10, 100, 1000, 10000)
        if str(place) in by_carry_col_recs
    }

    # 2. Per-row exact match on board-output tasks where parsed_board is recorded.
    row_matches = {str(r): 0 for r in ROWS}
    n_boards = 0
    for rec in records:
        if rec["task"] not in ("yupana_simplify", "decimal_to_yupana"):
            continue
        parsed_grid = rec.get("parsed_board")
        if not parsed_grid or len(parsed_grid) != len(ROWS):
            continue
        target_grid = decimal_to_yupana(rec["expected"]).grid
        n_boards += 1
        for r_idx, row_val in enumerate(ROWS):
            if tuple(parsed_grid[r_idx]) == target_grid[r_idx]:
                row_matches[str(row_val)] += 1

    by_board_row: dict[str, dict[str, Any]] = {}
    if n_boards > 0:
        for row_val in ROWS:
            k = row_matches[str(row_val)]
            lo, hi = wilson_ci(k, n_boards)
            by_board_row[str(row_val)] = {
                "n_boards": n_boards,
                "n_row_exact": k,
                "row_accuracy": round(k / n_boards, 6),
                "ci_95": [lo, hi],
            }

    return {
        "by_carry_column": by_carry_column,
        "by_board_row": by_board_row,
    }


def summarize_model_predictions(
    *,
    name: str,
    provider: str,
    model_id: str,
    configured_params: dict[str, Any],
    call_records: Sequence[dict[str, Any]],
    run_date_utc: str | None = None,
) -> dict[str, Any]:
    """Build the complete per-model results block from ``call_records``."""
    finish_reasons: Counter[str] = Counter()
    total_input_tokens = 0
    total_output_tokens = 0
    last_effective_params: dict[str, Any] = {}

    for rec in call_records:
        finish_reasons[rec["finish_reason"]] += 1
        total_input_tokens += rec.get("input_tokens") or 0
        total_output_tokens += rec.get("output_tokens") or 0
        if rec.get("effective_params"):
            last_effective_params = dict(rec["effective_params"])

    # Normalize effective_params to explicitly surface temperature, reasoning_effort, max_tokens.
    effective_params_normalized: dict[str, Any] = {
        "model": last_effective_params.get("model", model_id),
        "temperature": last_effective_params.get("temperature"),
        "reasoning_effort": last_effective_params.get("reasoning_effort"),
        "max_tokens": last_effective_params.get(
            "max_tokens", last_effective_params.get("max_completion_tokens")
        ),
    }
    if "max_completion_tokens" in last_effective_params:
        effective_params_normalized["max_completion_tokens"] = last_effective_params[
            "max_completion_tokens"
        ]

    def _group_summarize(key_fn) -> dict[str, dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in call_records:
            grouped[key_fn(rec)].append(rec)
        return {k: summarize_slice(grouped[k]) for k in sorted(grouped)}

    by_task = _group_summarize(lambda r: r["task"])
    micro_overall = summarize_slice(call_records)
    task_accs = [
        v["accuracy"] for v in by_task.values() if v["accuracy"] is not None
    ]
    macro_accuracy = (
        round(sum(task_accs) / len(task_accs), 6) if task_accs else None
    )
    boot_lo, boot_hi = cluster_bootstrap_overall_ci(
        call_records, n_resamples=10_000, seed=0
    )
    overall = {
        **micro_overall,
        "definition": "macro_average_across_tasks",
        "ci_method": "cluster_bootstrap_pair_id_10000",
        "accuracy": macro_accuracy,
        "ci_95": [boot_lo, boot_hi],
        "micro_accuracy": micro_overall["accuracy"],
        "micro_ci_95": micro_overall["ci_95"],
    }

    by_carries_bin = {
        b: summarize_slice([r for r in call_records if r["carries_bin"] == b])
        for b in CARRY_BINS
        if any(r["carries_bin"] == b for r in call_records)
    }

    by_task_and_carries_bin: dict[str, dict[str, Any]] = {}
    for task_name in sorted({r["task"] for r in call_records}):
        task_recs = [r for r in call_records if r["task"] == task_name]
        by_task_and_carries_bin[task_name] = {
            b: summarize_slice([r for r in task_recs if r["carries_bin"] == b])
            for b in CARRY_BINS
            if any(r["carries_bin"] == b for r in task_recs)
        }

    run_ts = run_date_utc or datetime.now(timezone.utc).isoformat()
    return {
        "name": name,
        "provider": provider,
        "model_id": model_id,
        "run_date_utc": run_ts,
        "configured_params": configured_params,
        "effective_params": effective_params_normalized,
        "truncation_count": micro_overall["n_truncated"],
        "api_error_count": micro_overall["n_api_error"],
        "finish_reason_counts": dict(sorted(finish_reasons.items())),
        "token_totals": {
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "total_tokens": total_input_tokens + total_output_tokens,
        },
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "overall": overall,
        "by_representation": _group_summarize(lambda r: r["representation"]),
        "by_task": by_task,
        "by_difficulty": _group_summarize(lambda r: r["difficulty"]),
        "by_task_and_difficulty": _group_summarize(
            lambda r: f"{r['task']}__{r['difficulty']}"
        ),
        "by_carries_bin": by_carries_bin,
        "by_task_and_carries_bin": by_task_and_carries_bin,
        "yupana_simplify_taxonomy": compute_yupana_simplify_taxonomy(call_records),
        "yupana_moves_metrics": compute_yupana_moves_metrics(call_records),
        "error_analysis": compute_error_analysis(call_records),
        "paired_yupana_vs_decimal": compute_paired_analysis(call_records),
        "predictions": list(call_records),
    }


def _paired_summary_for_pairs(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]
) -> dict[str, Any]:
    """Compute paired comparison between ``yupana_to_decimal`` and ``decimal_to_decimal``."""
    n_total = len(pairs)
    completed = [
        (y, d)
        for y, d in pairs
        if y["status"] not in ("truncated", "api_error")
        and d["status"] not in ("truncated", "api_error")
    ]
    n_completed = len(completed)
    n_excluded = n_total - n_completed

    both_correct = 0
    both_wrong = 0
    decimal_only = 0
    yupana_only = 0

    for y_rec, d_rec in completed:
        y_ok = y_rec["status"] == "correct"
        d_ok = d_rec["status"] == "correct"
        if y_ok and d_ok:
            both_correct += 1
        elif not y_ok and not d_ok:
            both_wrong += 1
        elif d_ok and not y_ok:
            decimal_only += 1
        else:
            yupana_only += 1

    yupana_correct = both_correct + yupana_only
    decimal_correct = both_correct + decimal_only
    y_acc = round(yupana_correct / n_completed, 6) if n_completed > 0 else None
    d_acc = round(decimal_correct / n_completed, 6) if n_completed > 0 else None
    gap = round(y_acc - d_acc, 6) if (y_acc is not None and d_acc is not None) else None

    discordant = decimal_only + yupana_only
    chi2_cc = (
        round((max(0.0, abs(decimal_only - yupana_only) - 1.0) ** 2) / discordant, 6)
        if discordant > 0
        else 0.0
    )

    return {
        "n_pairs_total": n_total,
        "n_pairs_completed": n_completed,
        "n_pairs_excluded_truncated": n_excluded,
        "yupana_accuracy": y_acc,
        "yupana_ci_95": list(wilson_ci(yupana_correct, n_completed)),
        "decimal_accuracy": d_acc,
        "decimal_ci_95": list(wilson_ci(decimal_correct, n_completed)),
        "accuracy_gap": gap,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "decimal_only_correct": decimal_only,
        "yupana_only_correct": yupana_only,
        "discordant_total": discordant,
        "mcnemar_chi2_cc": chi2_cc,
        "mcnemar_exact_p": mcnemar_exact_p(decimal_only, yupana_only),
    }


def compute_paired_analysis(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Group by ``pair_id`` and compare ``yupana_to_decimal`` vs ``decimal_to_decimal``."""
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        pair_id = rec.get("pair_id")
        if pair_id and rec["task"] in ("yupana_to_decimal", "decimal_to_decimal"):
            by_pair[pair_id][rec["task"]] = rec

    all_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    by_diff: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)

    for tasks_map in by_pair.values():
        if "yupana_to_decimal" in tasks_map and "decimal_to_decimal" in tasks_map:
            pair = (tasks_map["yupana_to_decimal"], tasks_map["decimal_to_decimal"])
            all_pairs.append(pair)
            by_diff[pair[0]["difficulty"]].append(pair)

    return {
        "overall": _paired_summary_for_pairs(all_pairs),
        "by_difficulty": {
            diff: _paired_summary_for_pairs(pairs)
            for diff, pairs in sorted(by_diff.items())
        },
    }


def _run_interactive_moves(
    model: BaseModel,
    stacked: YupanaBoard,
    serialization: str,
    max_turns: int,
) -> tuple[dict[str, Any], list[str], str, int, int, float, dict[str, Any]]:
    """Run ``yupana_moves`` interactively: one move per model call, engine returns updated board."""
    current = stacked
    steps: list[dict[str, Any]] = []
    raw_turns: list[str] = []
    total_in = 0
    total_out = 0
    total_lat = 0.0
    last_eff: dict[str, Any] = {}
    last_finish = "stop"
    error_type: str | None = None
    first_error_step: int | None = None
    first_illegal_step: int | None = None
    extra_moves = 0
    has_done = False
    attempted_moves = 0
    illegal_moves = 0

    for turn in range(1, max_turns + 1):
        turn_prompt = (
            "You are simplifying a 5x4 Inca yupana board (Tawa Pukllay method) one move at a time.\n"
            "Rows represent powers of 10 (10000, 1000, 100, 10, 1) and columns represent weights (5, 3, 2, 1).\n"
            "Columns from left to right are C5, C3, C2, C1 (column 5 is leftmost; column 1 is rightmost).\n"
            "Goal: reduce the board to its unique canonical form (fewest seeds per row, max 1 seed per cell).\n\n"
            "Legal Tawa Pukllay moves (apply to target row r in {1, 10, 100, 1000, 10000}):\n"
            "- iskay@r       : requires >=2 in C2 -> C2-2, C3+1, C1+1\n"
            "- kimsa@r       : requires >=2 in C3 -> C3-2, C5+1, C1+1\n"
            "- pisqa@r       : requires >=2 in C5 -> C5-2, C1+1 in row 10*r (illegal at row 10000)\n"
            "- kikin-2@r     : requires >=2 in C1 -> C1-2, C2+1\n"
            "- kikin-3@r     : requires >=3 in C1 -> C1-3, C3+1\n"
            "- kikin-5@r     : requires >=5 in C1 -> C1-5, C5+1\n"
            "- pichana-1-2@r : requires >=1 in C1 and C2 -> C1-1, C2-1, C3+1\n"
            "- pichana-2-3@r : requires >=1 in C2 and C3 -> C2-1, C3-1, C5+1\n\n"
            f"Current board (turn {turn}):\n"
            f"{current.to_ascii(serialization=serialization)}\n\n"
            "You may briefly check the row counts before deciding, then end your reply with:\n"
            "Answer: <move>@<row>\n"
            "or:\n"
            "Answer: DONE\n"
            "if the board is already canonical."
        )
        resp = model.generate(turn_prompt)
        last_finish = resp.finish_reason
        total_in += resp.input_tokens or 0
        total_out += resp.output_tokens or 0
        total_lat += resp.latency_s
        if resp.effective_params:
            last_eff = dict(resp.effective_params)
        raw_turns.append(f"[turn {turn}] {resp.text}")

        if resp.is_truncated:
            error_type = "truncated"
            first_error_step = None
            break

        parsed_moves, turn_done, _ = parse_moves_answer(resp.text)
        if turn_done and not parsed_moves:
            has_done = True
            break
        if not parsed_moves:
            attempted_moves += 1
            illegal_moves += 1
            error_type = "unparseable"
            first_error_step = turn
            first_illegal_step = turn
            steps.append(
                {
                    "n": turn,
                    "move": resp.text.strip()[:40],
                    "row": None,
                    "legal": False,
                    "board_after": [list(r) for r in current.grid],
                    "changed_cells": [],
                    "error": f"unparseable: no move found in {resp.text!r}",
                }
            )
            break

        move_str = parsed_moves[0]
        if current.is_canonical():
            extra_moves += 1
            if turn_done:
                has_done = True
                break
            continue

        attempted_moves += 1
        parsed_name = move_str
        parsed_row: int | None = None
        try:
            parsed_name, parsed_row = parse_move_spec(move_str)
            next_board, changed = apply_move(current, move_str)
            steps.append(
                {
                    "n": turn,
                    "move": parsed_name,
                    "row": parsed_row,
                    "legal": True,
                    "board_after": [list(r) for r in next_board.grid],
                    "changed_cells": changed,
                    "error": None,
                }
            )
            current = next_board
            if current.is_canonical() and turn_done:
                has_done = True
                break
        except YupanaOverflowError as exc:
            illegal_moves += 1
            error_type = "overflow"
            first_error_step = turn
            first_illegal_step = turn
            steps.append(
                {
                    "n": turn,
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
            illegal_moves += 1
            msg = str(exc)
            error_type = (
                "precondition_failed"
                if msg.startswith("precondition_failed:")
                else "unparseable"
            )
            first_error_step = turn
            first_illegal_step = turn
            steps.append(
                {
                    "n": turn,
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
        first_error_step = len(steps) + 1

    validated = {
        "solved": solved,
        "clean_solved": solved and extra_moves == 0,
        "error_type": error_type,
        "first_error_step": first_error_step,
        "first_illegal_step": first_illegal_step,
        "extra_moves": extra_moves,
        "missing_done": solved and not has_done,
        "num_legal_steps": sum(1 for s in steps if s["legal"]),
        "attempted_moves": attempted_moves,
        "illegal_moves": illegal_moves,
        "final_board": [list(r) for r in current.grid],
        "steps": steps,
    }
    return validated, raw_turns, last_finish, total_in, total_out, total_lat, last_eff


def evaluate_model_on_rows(
    model: BaseModel,
    rows: Sequence[dict[str, Any]],
    *,
    workers: int = 1,
    with_states: bool = False,
    interactive: bool = False,
    max_turns: int | None = None,
) -> dict[str, Any]:
    """Run ``model`` over ``rows`` (optionally concurrently) and compute full stats."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    def _eval_one(row: dict[str, Any]) -> tuple[dict[str, Any], str, int, int, dict[str, Any]]:
        task = row["task"]
        expected = row["answer"]

        # Interactive mode for yupana_moves: engine feeds updated board after each move.
        if task == "yupana_moves" and interactive:
            ser = row.get("serialization", DEFAULT_SERIALIZATION)
            stacked = stack_boards(decimal_to_yupana(a) for a in row["addends"])
            target_board = decimal_to_yupana(expected)
            _, ref_moves = simplify_with_trace(stacked)
            ref_len = len(ref_moves)
            bfs_len = shortest_solution_length(stacked)
            eff_max_turns = max_turns if max_turns is not None else max(1, 3 * ref_len)
            try:
                (
                    val,
                    raw_turns,
                    fin,
                    in_tok,
                    out_tok,
                    lat,
                    eff_params,
                ) = _run_interactive_moves(model, stacked, ser, eff_max_turns)
            except Exception as exc:
                err_msg = str(exc)
                low_err = err_msg.lower()
                fin_err = (
                    "content_filter"
                    if ("safety" in low_err or "usage policy" in low_err or "flagged" in low_err)
                    else "api_error"
                )
                rec_err: dict[str, Any] = {
                    "id": row["id"],
                    "pair_id": row.get("pair_id"),
                    "task": task,
                    "representation": row["representation"],
                    "serialization": ser,
                    "difficulty": row["difficulty"],
                    "carries": row["carries"],
                    "carries_bin": carries_bin(row["carries"]),
                    "carry_columns": carry_column_positions(row["addends"]),
                    "expected": expected,
                    "predicted": None,
                    "status": "api_error",
                    "parse_mode": fin_err,
                    "finish_reason": fin_err,
                    "error": err_msg[:240],
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "latency_s": 0.0,
                    "effective_params": {},
                }
                return rec_err, fin_err, 0, 0, {}

            status = (
                "truncated"
                if val["error_type"] == "truncated"
                else ("correct" if val["solved"] else "wrong")
            )
            final_grid = val["final_board"]
            final_val = YupanaBoard(tuple(tuple(r) for r in final_grid)).to_int()  # type: ignore[arg-type]
            prog, rows_canon = _compute_progress_metrics(stacked, final_grid, target_board)
            ferr = val["first_error_step"]
            norm_ferr = (
                round(ferr / ref_len, 4) if (ferr is not None and ref_len > 0) else None
            )
            rec_i: dict[str, Any] = {
                "id": row["id"],
                "pair_id": row.get("pair_id"),
                "task": task,
                "representation": row["representation"],
                "serialization": ser,
                "difficulty": row["difficulty"],
                "carries": row["carries"],
                "carries_bin": carries_bin(row["carries"]),
                "carry_columns": carry_column_positions(row["addends"]),
                "expected": expected,
                "predicted": final_val if val["solved"] else None,
                "status": status,
                "parse_mode": "interactive_moves",
                "finish_reason": fin,
                "raw_response": "\n".join(raw_turns),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "latency_s": round(lat, 4),
                "effective_params": eff_params,
                "parsed_board": final_grid,
                "move_trace": val["steps"],
                "first_error_step": ferr,
                "normalized_first_error_step": norm_ferr,
                "first_illegal_step": val["first_illegal_step"],
                "move_error_type": val["error_type"],
                "extra_moves": val["extra_moves"],
                "missing_done": val["missing_done"],
                "num_legal_steps": val["num_legal_steps"],
                "attempted_moves": val["attempted_moves"],
                "illegal_moves": val["illegal_moves"],
                "reference_num_steps": ref_len,
                "bfs_shortest_steps": bfs_len,
                "steps_vs_reference": val["num_legal_steps"] - ref_len,
                "steps_vs_bfs_shortest": val["num_legal_steps"] - bfs_len,
                "progress": prog,
                "rows_canonical_fraction": rows_canon,
                "max_turns_allowed": eff_max_turns,
            }
            return rec_i, fin, in_tok, out_tok, eff_params

        prompt_to_send = row["prompt"]
        if task == "yupana_moves" and with_states:
            prompt_to_send = (
                prompt_to_send
                + "\n\nIMPORTANT: Inside your final Answer: block, write the complete updated 5x4 ASCII board "
                "(all 5 rows: 10000, 1000, 100, 10, 1) immediately after EACH move, like:\n"
                "Answer:\n"
                "1. <move>@<row>\n"
                "Row   |  5 |  3 |  2 |  1\n"
                "------+----+----+----+----\n"
                "10000 |  0 |  0 |  0 |  0\n"
                " 1000 |  0 |  0 |  0 |  0\n"
                "  100 |  0 |  0 |  0 |  0\n"
                "   10 |  0 |  0 |  0 |  0\n"
                "    1 |  0 |  0 |  0 |  0\n"
                "2. <move>@<row>\n"
                "...\n"
                "DONE"
            )

        try:
            resp = model.generate(prompt_to_send)
        except Exception as exc:
            err_msg = str(exc)
            low_err = err_msg.lower()
            fin = (
                "content_filter"
                if ("safety" in low_err or "usage policy" in low_err or "flagged" in low_err)
                else "api_error"
            )
            rec: dict[str, Any] = {
                "id": row["id"],
                "pair_id": row.get("pair_id"),
                "task": task,
                "representation": row["representation"],
                "serialization": row.get("serialization"),
                "difficulty": row["difficulty"],
                "carries": row["carries"],
                "carries_bin": carries_bin(row["carries"]),
                "expected": expected,
                "predicted": None,
                "status": "api_error",
                "parse_mode": fin,
                "finish_reason": fin,
                "error": err_msg[:240],
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_s": 0.0,
                "effective_params": {},
            }
            return rec, fin, 0, 0, {}

        predicted_val: int | None = None
        parsed_board_grid: list[list[int]] | None = None
        value_correct: bool | None = None
        moves_extra: dict[str, Any] = {}

        if resp.is_truncated:
            status = "truncated"
            parse_mode = "truncated"
            if task == "yupana_moves":
                stacked = stack_boards(decimal_to_yupana(a) for a in row["addends"])
                target_board = decimal_to_yupana(expected)
                _, ref_moves = simplify_with_trace(stacked)
                bfs_len = shortest_solution_length(stacked)
                prog, rows_canon = _compute_progress_metrics(
                    stacked, stacked.grid, target_board
                )
                moves_extra = {
                    "move_trace": [],
                    "first_error_step": None,
                    "normalized_first_error_step": None,
                    "first_illegal_step": None,
                    "state_divergence_step": None,
                    "move_error_type": "truncated",
                    "extra_moves": 0,
                    "missing_done": False,
                    "num_legal_steps": 0,
                    "attempted_moves": 0,
                    "illegal_moves": 0,
                    "reference_num_steps": len(ref_moves),
                    "bfs_shortest_steps": bfs_len,
                    "steps_vs_reference": None,
                    "steps_vs_bfs_shortest": None,
                    "progress": prog,
                    "rows_canonical_fraction": rows_canon,
                }
        elif task == "yupana_moves":
            ser = row.get("serialization", DEFAULT_SERIALIZATION)
            stacked = stack_boards(decimal_to_yupana(a) for a in row["addends"])
            target_board = decimal_to_yupana(expected)
            _, ref_moves = simplify_with_trace(stacked)
            ref_len = len(ref_moves)
            bfs_len = shortest_solution_length(stacked)

            claimed_boards: list[YupanaBoard | None] = []
            if with_states:
                items, has_done, parse_mode = parse_moves_with_states_answer(
                    resp.text, serialization=ser
                )
                parsed_moves = [m for m, _ in items]
                claimed_boards = [b for _, b in items]
            else:
                parsed_moves, has_done, parse_mode = parse_moves_answer(resp.text)

            if parse_mode == "unparseable":
                status = "wrong"
                prog, rows_canon = _compute_progress_metrics(
                    stacked, stacked.grid, target_board
                )
                moves_extra = {
                    "move_trace": [],
                    "first_error_step": 1,
                    "normalized_first_error_step": (
                        round(1 / ref_len, 4) if ref_len > 0 else None
                    ),
                    "first_illegal_step": 1,
                    "state_divergence_step": None,
                    "move_error_type": "unparseable",
                    "extra_moves": 0,
                    "missing_done": True,
                    "num_legal_steps": 0,
                    "attempted_moves": 0,
                    "illegal_moves": 0,
                    "reference_num_steps": ref_len,
                    "bfs_shortest_steps": bfs_len,
                    "steps_vs_reference": None,
                    "steps_vs_bfs_shortest": None,
                    "progress": prog,
                    "rows_canonical_fraction": rows_canon,
                }
            else:
                val = validate_trace(stacked, parsed_moves, has_done=has_done)
                status = "correct" if val["solved"] else "wrong"
                parsed_board_grid = val["final_board"]  # type: ignore[assignment]
                if val["solved"]:
                    predicted_val = expected

                state_div_step: int | None = None
                if with_states:
                    for idx, step in enumerate(val["steps"]):
                        if not step["legal"]:
                            break
                        if idx < len(claimed_boards) and claimed_boards[idx] is not None:
                            true_grid = tuple(tuple(r) for r in step["board_after"])
                            if claimed_boards[idx].grid != true_grid:  # type: ignore[union-attr]
                                state_div_step = idx + 1
                                break

                first_illegal: int | None = None
                if val["error_type"] in ("precondition_failed", "overflow", "unparseable"):
                    first_illegal = val["first_error_step"]

                ferr = val["first_error_step"]
                norm_ferr = (
                    round(ferr / ref_len, 4)
                    if (ferr is not None and ref_len > 0)
                    else None
                )
                prog, rows_canon = _compute_progress_metrics(
                    stacked, val["final_board"], target_board
                )
                n_attempted = len(val["steps"])
                n_illegal = sum(1 for s in val["steps"] if not s["legal"])
                moves_extra = {
                    "move_trace": val["steps"],
                    "first_error_step": ferr,
                    "normalized_first_error_step": norm_ferr,
                    "first_illegal_step": first_illegal,
                    "state_divergence_step": state_div_step,
                    "move_error_type": val["error_type"],
                    "extra_moves": val["extra_moves"],
                    "missing_done": val["missing_done"],
                    "num_legal_steps": val["num_legal_steps"],
                    "attempted_moves": n_attempted,
                    "illegal_moves": n_illegal,
                    "reference_num_steps": ref_len,
                    "bfs_shortest_steps": bfs_len,
                    "steps_vs_reference": val["num_legal_steps"] - ref_len,
                    "steps_vs_bfs_shortest": val["num_legal_steps"] - bfs_len,
                    "progress": prog,
                    "rows_canonical_fraction": rows_canon,
                }
        elif task in ("yupana_simplify", "decimal_to_yupana"):
            ser = row.get("serialization", DEFAULT_SERIALIZATION)
            board, parse_mode = parse_yupana_answer(resp.text, serialization=ser)
            if board is None:
                status = "wrong"
                value_correct = False
            else:
                predicted_val = board.to_int()
                parsed_board_grid = [list(r) for r in board.grid]
                value_correct = predicted_val == expected
                canonical_target = decimal_to_yupana(expected)
                status = "correct" if board == canonical_target else "wrong"
        else:
            predicted_val, parse_mode = parse_integer_answer(resp.text)
            if predicted_val is None:
                status = "wrong"
            else:
                status = "correct" if predicted_val == expected else "wrong"

        rec: dict[str, Any] = {
            "id": row["id"],
            "pair_id": row.get("pair_id"),
            "task": task,
            "representation": row["representation"],
            "serialization": row.get("serialization"),
            "difficulty": row["difficulty"],
            "carries": row["carries"],
            "carries_bin": carries_bin(row["carries"]),
            "carry_columns": carry_column_positions(row["addends"]) if row.get("addends") else [],
            "expected": expected,
            "predicted": predicted_val,
            "status": status,
            "parse_mode": parse_mode,
            "finish_reason": resp.finish_reason,
            "raw_response": resp.text,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "latency_s": round(resp.latency_s, 4),
            "effective_params": resp.effective_params,
        }
        if parsed_board_grid is not None:
            rec["parsed_board"] = parsed_board_grid
        if value_correct is not None:
            rec["value_correct"] = value_correct
        if moves_extra:
            rec.update(moves_extra)
        return (
            rec,
            resp.finish_reason,
            resp.input_tokens or 0,
            resp.output_tokens or 0,
            resp.effective_params,
        )

    if workers == 1 or len(rows) <= 1:
        raw_outputs = [_eval_one(row) for row in rows]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            raw_outputs = list(pool.map(_eval_one, rows))

    call_records = [rec for rec, *_ in raw_outputs]
    return summarize_model_predictions(
        name=model.config.name,
        provider=model.config.provider,
        model_id=model.config.model_id,
        configured_params={
            "base_url": model.config.resolved_base_url(),
            "temperature": model.config.temperature,
            "max_tokens": model.config.max_tokens,
        },
        call_records=call_records,
    )


def build_dry_run_report(
    rows: Sequence[dict[str, Any]],
    configs: Sequence[ModelConfig],
    *,
    with_states: bool = False,
    interactive: bool = False,
) -> dict[str, Any]:
    """Estimate call counts, token ranges, and USD cost ranges without any API call."""
    ref_lens = [
        len(r["reference_moves"]) if "reference_moves" in r else 8
        for r in rows
    ]
    total_ref_moves = sum(ref_lens)
    avg_ref_moves = (total_ref_moves / len(rows)) if rows else 0.0

    if interactive:
        # Each interactive turn sends a compact ~520-char prompt (no few-shot example).
        # Ideal solved run = ref_len + 1 (DONE); worst-case cap = 3 * ref_len.
        est_calls_low = total_ref_moves + len(rows) if rows else 0
        est_calls_high = max(est_calls_low, 3 * total_ref_moves) if rows else 0
        est_in_low = est_calls_low * 120
        est_in_high = est_calls_high * 175
    else:
        # Character-based token heuristic: ~3.2 to 4.5 chars per token.
        extra_chars = 80 if with_states else 0
        total_chars = sum(len(r["prompt"]) + extra_chars for r in rows)
        est_in_low = max(1, int(total_chars / 4.5)) if rows else 0
        est_in_high = max(1, int(total_chars / 3.2)) if rows else 0
        est_calls_low = len(rows)
        est_calls_high = len(rows)

    models_report: list[dict[str, Any]] = []
    grand_calls_low = 0
    grand_calls_high = 0
    grand_cost_low = 0.0
    grand_cost_high = 0.0

    for cfg in configs:
        grand_calls_low += est_calls_low
        grand_calls_high += est_calls_high

        if interactive:
            per_out_low = min(6, cfg.max_tokens)
            per_out_high = min(25, cfg.max_tokens)
            est_out_low = est_calls_low * per_out_low
            est_out_high = est_calls_high * per_out_high
        elif with_states:
            # Each step writes a move + 5x4 ASCII board (~65-95 output tokens per step).
            per_out_low = min(int(max(120, avg_ref_moves * 65)), cfg.max_tokens)
            per_out_high = min(int(max(450, avg_ref_moves * 120)), cfg.max_tokens)
            est_out_low = len(rows) * per_out_low
            est_out_high = len(rows) * per_out_high
        else:
            # Typical output tokens: short answer (~40-120 tok) up to min(350, max_tokens).
            per_out_low = min(40, cfg.max_tokens)
            per_out_high = min(350, cfg.max_tokens)
            est_out_low = len(rows) * per_out_low
            est_out_high = len(rows) * per_out_high

        if cfg.provider == "mock":
            cost_low, cost_high = 0.0, 0.0
            pricing_note = "mock (zero cost)"
        elif cfg.input_cost_per_1m is not None and cfg.output_cost_per_1m is not None:
            cost_low = (
                est_in_low * cfg.input_cost_per_1m + est_out_low * cfg.output_cost_per_1m
            ) / 1_000_000.0
            cost_high = (
                est_in_high * cfg.input_cost_per_1m
                + est_out_high * cfg.output_cost_per_1m
            ) / 1_000_000.0
            pricing_note = (
                f"configured (${cfg.input_cost_per_1m}/1M in, ${cfg.output_cost_per_1m}/1M out)"
            )
        else:
            cost_low = (
                est_in_low * _DEFAULT_INPUT_PRICE_RANGE[0]
                + est_out_low * _DEFAULT_OUTPUT_PRICE_RANGE[0]
            ) / 1_000_000.0
            cost_high = (
                est_in_high * _DEFAULT_INPUT_PRICE_RANGE[1]
                + est_out_high * _DEFAULT_OUTPUT_PRICE_RANGE[1]
            ) / 1_000_000.0
            pricing_note = "reference range ($0.15-$15/1M in, $0.60-$60/1M out)"

        grand_cost_low += cost_low
        grand_cost_high += cost_high
        model_entry: dict[str, Any] = {
            "name": cfg.name,
            "provider": cfg.provider,
            "model_id": cfg.model_id,
            "calls": est_calls_low if not interactive else [est_calls_low, est_calls_high],
            "max_tokens": cfg.max_tokens,
            "estimated_input_tokens": [est_in_low, est_in_high],
            "estimated_output_tokens": [est_out_low, est_out_high],
            "estimated_cost_usd": [round(cost_low, 4), round(cost_high, 4)],
            "pricing_basis": pricing_note,
        }
        models_report.append(model_entry)

    report: dict[str, Any] = {
        "dry_run": True,
        "dataset_rows_selected": len(rows),
        "mode": (
            "interactive"
            if interactive
            else ("with_states" if with_states else "standard")
        ),
        "total_api_calls": (
            grand_calls_low if not interactive else [grand_calls_low, grand_calls_high]
        ),
        "total_estimated_cost_usd": [round(grand_cost_low, 4), round(grand_cost_high, 4)],
        "models": models_report,
    }
    if interactive or with_states:
        report["sum_reference_moves"] = total_ref_moves
        report["avg_reference_moves"] = round(avg_ref_moves, 2)
    return report


def run_evaluation(
    *,
    dataset_path: str | Path,
    configs: Sequence[ModelConfig],
    output_path: str | Path | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    workers: int = 1,
    repeats: int = 1,
    tasks_filter: Sequence[str] | None = None,
    with_states: bool = False,
    interactive: bool = False,
    max_turns: int | None = None,
) -> dict[str, Any]:
    """Load dataset, apply ``--limit``, and run either dry-run or full evaluation."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if interactive and limit is None:
        raise ValueError("--interactive mode requires --limit to bound API calls")

    rows = load_jsonl(dataset_path)
    if tasks_filter:
        allowed_tasks = set(tasks_filter)
        rows = [r for r in rows if r["task"] in allowed_tasks]
    rows = apply_limit(rows, limit)

    if dry_run:
        report = build_dry_run_report(
            rows, configs, with_states=with_states, interactive=interactive
        )
        if repeats > 1:
            report["repeats"] = repeats
            if isinstance(report["total_api_calls"], list):
                report["total_api_calls"] = [c * repeats for c in report["total_api_calls"]]
            else:
                report["total_api_calls"] *= repeats
            report["total_estimated_cost_usd"] = [
                round(c * repeats, 4) for c in report["total_estimated_cost_usd"]
            ]
        return report

    dataset_version = rows[0].get("dataset_version") if rows else None
    split = rows[0].get("split") if rows else None

    models_results: list[dict[str, Any]] = []
    for cfg in configs:
        if repeats == 1:
            model = build_model(cfg)
            models_results.append(
                evaluate_model_on_rows(
                    model,
                    rows,
                    workers=workers,
                    with_states=with_states,
                    interactive=interactive,
                    max_turns=max_turns,
                )
            )
        else:
            repeat_runs: list[dict[str, Any]] = []
            for r_idx in range(repeats):
                run_cfg = cfg
                if cfg.provider == "mock":
                    from dataclasses import replace

                    run_cfg = replace(cfg, mock_seed=cfg.mock_seed + r_idx)
                repeat_runs.append(
                    evaluate_model_on_rows(
                        build_model(run_cfg),
                        rows,
                        workers=workers,
                        with_states=with_states,
                        interactive=interactive,
                        max_turns=max_turns,
                    )
                )
            primary = repeat_runs[0]
            ov_vals = [
                r["overall"]["accuracy"]
                for r in repeat_runs
                if r["overall"]["accuracy"] is not None
            ]
            by_task_stats: dict[str, dict[str, float | None]] = {}
            for t_name in sorted(primary["by_task"]):
                t_vals = [
                    r["by_task"][t_name]["accuracy"]
                    for r in repeat_runs
                    if r["by_task"].get(t_name, {}).get("accuracy") is not None
                ]
                by_task_stats[t_name] = {
                    "mean": round(statistics.mean(t_vals), 6) if t_vals else None,
                    "std": round(statistics.stdev(t_vals), 6) if len(t_vals) > 1 else 0.0,
                }
            primary["repeats_summary"] = {
                "k": repeats,
                "overall_mean": round(statistics.mean(ov_vals), 6) if ov_vals else None,
                "overall_std": round(statistics.stdev(ov_vals), 6) if len(ov_vals) > 1 else 0.0,
                "per_repeat_overall": ov_vals,
                "by_task": by_task_stats,
            }
            models_results.append(primary)

    results: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "dataset_version": dataset_version,
        "split": split,
        "limit_per_cell": limit,
        "total_examples": len(rows),
        "models": models_results,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = (json.dumps(results, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        out.write_bytes(raw)

    return results


def compare_public_vs_private(
    public_results: dict[str, Any],
    private_results: dict[str, Any],
) -> dict[str, Any]:
    """Build a side-by-side public vs private accuracy comparison per model."""
    pub_by_name = {m["name"]: m for m in public_results.get("models", [])}
    priv_by_name = {m["name"]: m for m in private_results.get("models", [])}

    comparisons: list[dict[str, Any]] = []
    for name in pub_by_name:
        if name not in priv_by_name:
            continue
        pub_m = pub_by_name[name]
        priv_m = priv_by_name[name]
        pub_ov = pub_m["overall"]["accuracy"]
        priv_ov = priv_m["overall"]["accuracy"]
        delta_ov = (
            round(priv_ov - pub_ov, 6)
            if (pub_ov is not None and priv_ov is not None)
            else None
        )

        by_task_cmp: dict[str, dict[str, Any]] = {}
        for task in sorted(set(pub_m["by_task"]) | set(priv_m["by_task"])):
            p_acc = pub_m["by_task"].get(task, {}).get("accuracy")
            r_acc = priv_m["by_task"].get(task, {}).get("accuracy")
            by_task_cmp[task] = {
                "public_accuracy": p_acc,
                "public_ci_95": pub_m["by_task"].get(task, {}).get("ci_95"),
                "private_accuracy": r_acc,
                "private_ci_95": priv_m["by_task"].get(task, {}).get("ci_95"),
                "delta_private_minus_public": (
                    round(r_acc - p_acc, 6)
                    if (p_acc is not None and r_acc is not None)
                    else None
                ),
            }

        comparisons.append(
            {
                "name": name,
                "model_id": pub_m.get("model_id"),
                "public_overall_accuracy": pub_ov,
                "public_overall_ci_95": pub_m["overall"]["ci_95"],
                "private_overall_accuracy": priv_ov,
                "private_overall_ci_95": priv_m["overall"]["ci_95"],
                "delta_private_minus_public": delta_ov,
                "by_task": by_task_cmp,
            }
        )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "public_dataset": public_results.get("dataset_path"),
        "private_dataset": private_results.get("dataset_path"),
        "models": comparisons,
    }


def _parse_model_spec(spec: str) -> ModelConfig:
    """Parse ``provider:model_id[:max_tokens]`` CLI shorthand."""
    parts = spec.split(":")
    if len(parts) < 2 or len(parts) > 3:
        raise argparse.ArgumentTypeError(
            f"Invalid --model spec {spec!r}; expected provider:model_id[:max_tokens]"
        )
    provider, model_id = parts[0], parts[1]
    max_tokens = int(parts[2]) if len(parts) == 3 else 512
    return ModelConfig(
        name=f"{provider}/{model_id}",
        provider=provider,
        model_id=model_id,
        max_tokens=max_tokens,
    )


def _default_mock_configs() -> list[ModelConfig]:
    return [
        ModelConfig(
            name="mock-strong",
            provider="mock",
            model_id="mock-strong-v1",
            max_tokens=512,
            mock_seed=101,
            mock_accuracy={
                "decimal_to_decimal": 0.98,
                "yupana_to_decimal": 0.80,
                "yupana_simplify": 0.72,
            },
            mock_truncate_rate=0.02,
            mock_malformed_rate=0.01,
        ),
        ModelConfig(
            name="mock-weak",
            provider="mock",
            model_id="mock-weak-v1",
            max_tokens=256,
            mock_seed=202,
            mock_accuracy={
                "decimal_to_decimal": 0.85,
                "yupana_to_decimal": 0.45,
                "yupana_simplify": 0.35,
            },
            mock_truncate_rate=0.08,
            mock_malformed_rate=0.05,
        ),
    ]


def _load_models_config(path: Path) -> list[ModelConfig]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("models-config JSON must be a list of model config objects")
    return [ModelConfig(**item) for item in raw]


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate LLMs on yupana-bench JSONL datasets."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/test.jsonl"),
        help="Path to input JSONL split (default: data/test.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/results.json"),
        help="Path to write results JSON (default: results/results.json).",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=None,
        help="JSON file containing a list of ModelConfig definitions.",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Model shorthand 'provider:model_id[:max_tokens]' (repeatable).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run built-in deterministic MockModels (zero API cost).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to N examples per (difficulty, task) cell (preserving pair_id triples).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print call count and estimated token/cost range without calling any API.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent worker threads per model (default: 1).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of repeated passes per model to estimate run-to-run variance (default: 1).",
    )
    parser.add_argument(
        "--task",
        action="append",
        default=None,
        help="Filter to specific task(s), e.g. --task yupana_moves (repeatable).",
    )
    parser.add_argument(
        "--with-states",
        action="store_true",
        help="For yupana_moves, ask the model to also output the board state after each move.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="For yupana_moves, run turn-by-turn with the engine returning the board after each move (requires --limit).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Optional override for maximum turns per example in --interactive mode (default: 3x reference length).",
    )
    parser.add_argument(
        "--private-dataset",
        type=Path,
        default=None,
        help="Optional private_test JSONL path to evaluate and report public vs private accuracy side by side.",
    )
    parser.add_argument(
        "--private-output",
        type=Path,
        default=Path("results/private_comparison.json"),
        help="Output path for public vs private comparison JSON when --private-dataset is set.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)

    configs: list[ModelConfig] = []
    if args.models_config is not None:
        configs.extend(_load_models_config(args.models_config))
    for spec in args.model:
        configs.append(_parse_model_spec(spec))
    if args.mock or not configs:
        if not configs and not args.mock:
            raise SystemExit("Specify --mock, --model, or --models-config.")
        configs.extend(_default_mock_configs())

    result = run_evaluation(
        dataset_path=args.dataset,
        configs=configs,
        output_path=None if args.dry_run else args.output,
        limit=args.limit,
        dry_run=args.dry_run,
        workers=args.workers,
        repeats=args.repeats,
        tasks_filter=args.task,
        with_states=args.with_states,
        interactive=args.interactive,
        max_turns=args.max_turns,
    )

    if args.dry_run:
        if args.private_dataset is not None:
            priv_dry = run_evaluation(
                dataset_path=args.private_dataset,
                configs=configs,
                output_path=None,
                limit=args.limit,
                dry_run=True,
                workers=args.workers,
            )
            print(json.dumps({"public": result, "private": priv_dry}, indent=2))
        else:
            print(json.dumps(result, indent=2))
    else:
        summary: dict[str, Any] = {
            "dataset_path": result["dataset_path"],
            "total_examples": result["total_examples"],
            "output": str(args.output),
            "models": [
                {
                    "name": m["name"],
                    "overall": m["overall"],
                    "by_task": {k: v["accuracy"] for k, v in m["by_task"].items()},
                    "paired_overall": m["paired_yupana_vs_decimal"]["overall"],
                }
                for m in result["models"]
            ],
        }
        if args.private_dataset is not None:
            private_res = run_evaluation(
                dataset_path=args.private_dataset,
                configs=configs,
                output_path=None,
                limit=args.limit,
                dry_run=False,
                workers=args.workers,
            )
            comparison = compare_public_vs_private(result, private_res)
            args.private_output.parent.mkdir(parents=True, exist_ok=True)
            args.private_output.write_bytes(
                (json.dumps(comparison, indent=2, ensure_ascii=False) + "\n").encode(
                    "utf-8"
                )
            )
            summary["public_vs_private"] = comparison
            summary["private_output"] = str(args.private_output)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
