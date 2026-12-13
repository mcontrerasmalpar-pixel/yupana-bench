"""Gradio Space leaderboard for yupana-bench.

Reads ``results/results.json`` (falling back to ``results/mock_results.json``
if no real evaluation file is present) and renders overall rankings, paired
McNemar comparisons, difficulty/carry-bin breakdowns, and run metadata.

Run locally:
    python app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT_RESULTS_PATH = Path(
    os.environ.get("YUPANA_RESULTS_PATH", "leaderboard/v0.1/results.json")
)
FALLBACK_MOCK_PATH = Path("results/mock_results.json")


def resolve_results_path(path: Path | None = None) -> Path:
    """Return the results JSON path to display, falling back to mock results."""
    candidate = path or DEFAULT_RESULTS_PATH
    if candidate.exists():
        return candidate
    if FALLBACK_MOCK_PATH.exists():
        return FALLBACK_MOCK_PATH
    raise FileNotFoundError(
        f"No results file found at {candidate} or {FALLBACK_MOCK_PATH}. "
        "Run `python -m yupana_bench.evaluate --mock --output results/mock_results.json` first."
    )


def load_results(path: Path | None = None) -> tuple[dict[str, Any], Path]:
    """Load results JSON and return ``(data, resolved_path)``."""
    resolved = resolve_results_path(path)
    data = json.loads(resolved.read_text(encoding="utf-8"))
    return data, resolved


def _fmt_acc_ci(slice_data: dict[str, Any] | None) -> str:
    if not slice_data or slice_data.get("accuracy") is None:
        return "N/A"
    acc = slice_data["accuracy"] * 100.0
    lo, hi = slice_data.get("ci_95") or (None, None)
    n_total = slice_data.get("n", 0)
    if lo is None or hi is None:
        return f"{acc:.1f}% (n={n_total})"
    return f"{acc:.1f}% [{lo * 100:.1f}, {hi * 100:.1f}] (n={n_total})"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%"


def build_leaderboard_rows(data: dict[str, Any]) -> list[list[Any]]:
    """Build rows for the main leaderboard table, sorted by yupana_to_decimal accuracy."""
    models = sorted(
        data.get("models", []),
        key=lambda m: (
            m.get("by_task", {}).get("yupana_to_decimal", {}).get("accuracy") or -1.0,
            m.get("overall", {}).get("accuracy") or -1.0,
        ),
        reverse=True,
    )
    rows: list[list[Any]] = []
    for rank, m in enumerate(models, start=1):
        by_task = m.get("by_task", {})
        overall = m.get("overall", {})
        rows.append(
            [
                rank,
                m.get("name", ""),
                m.get("provider", ""),
                _fmt_acc_ci(by_task.get("yupana_to_decimal")),
                _fmt_acc_ci(by_task.get("yupana_simplify")),
                _fmt_acc_ci(by_task.get("decimal_to_decimal")),
                _fmt_acc_ci(overall),
                _fmt_pct(overall.get("truncated_rate")),
                m.get("total_input_tokens", 0) + m.get("total_output_tokens", 0),
            ]
        )
    return rows


def build_paired_rows(
    data: dict[str, Any], scope: str = "overall"
) -> list[list[Any]]:
    """Build paired comparison rows (yupana_to_decimal vs decimal_to_decimal)."""
    rows: list[list[Any]] = []
    for m in data.get("models", []):
        paired = m.get("paired_yupana_vs_decimal", {})
        block = (
            paired.get("overall", {})
            if scope == "overall"
            else paired.get("by_difficulty", {}).get(scope, {})
        )
        if not block:
            continue
        gap = block.get("accuracy_gap")
        gap_str = f"{gap * 100:+.1f} pp" if gap is not None else "N/A"
        rows.append(
            [
                m.get("name", ""),
                block.get("n_pairs_completed", 0),
                block.get("n_pairs_excluded_truncated", 0),
                _fmt_pct(block.get("yupana_accuracy")),
                _fmt_pct(block.get("decimal_accuracy")),
                gap_str,
                block.get("decimal_only_correct", 0),
                block.get("yupana_only_correct", 0),
                block.get("mcnemar_exact_p", "N/A"),
            ]
        )
    return rows


def build_difficulty_rows(data: dict[str, Any]) -> list[list[Any]]:
    """Build per-difficulty accuracy rows."""
    rows: list[list[Any]] = []
    for m in data.get("models", []):
        by_diff = m.get("by_difficulty", {})
        rows.append(
            [
                m.get("name", ""),
                _fmt_acc_ci(by_diff.get("easy")),
                _fmt_acc_ci(by_diff.get("medium")),
                _fmt_acc_ci(by_diff.get("hard")),
            ]
        )
    return rows


def build_carries_rows(data: dict[str, Any]) -> list[list[Any]]:
    """Build accuracy rows binned by base-10 column carries (0-1, 2, 3, 4+)."""
    rows: list[list[Any]] = []
    for m in data.get("models", []):
        by_bin = m.get("by_carries_bin", {})
        rows.append(
            [
                m.get("name", ""),
                _fmt_acc_ci(by_bin.get("0-1")),
                _fmt_acc_ci(by_bin.get("2")),
                _fmt_acc_ci(by_bin.get("3")),
                _fmt_acc_ci(by_bin.get("4+")),
            ]
        )
    return rows


def build_metadata_rows(data: dict[str, Any]) -> list[list[Any]]:
    """Build run metadata rows showing effective params and finish_reason counts."""
    rows: list[list[Any]] = []
    for m in data.get("models", []):
        rows.append(
            [
                m.get("name", ""),
                m.get("model_id", ""),
                json.dumps(m.get("effective_params", {})),
                json.dumps(m.get("finish_reason_counts", {})),
            ]
        )
    return rows


def create_app(results_path: Path | None = None):
    """Create and return the Gradio Blocks leaderboard application."""
    import gradio as gr

    data, resolved = load_results(results_path)
    is_mock = resolved.name == FALLBACK_MOCK_PATH.name or all(
        m.get("provider") == "mock" for m in data.get("models", [])
    )
    banner_note = (
        "> **MOCK DATA (local development fallback):** Displaying synthetic `MockModel` "
        f"results from `{resolved.as_posix()}`. Real published v0.1 results live in "
        "`leaderboard/v0.1/results.json`."
        if is_mock
        else f"Loaded public test evaluation results from `{resolved.as_posix()}`."
    )

    with gr.Blocks(title="yupana-bench Leaderboard") as demo:
        gr.Markdown(
            "# yupana-bench Leaderboard\n"
            "Comparing LLM addition across standard decimal notation and "
            "5×4 Inca yupana board states (Tawa Pukllay method, Dhavit Prem).\n\n"
            f"- **Dataset version:** `{data.get('dataset_version', 'unknown')}` | "
            f"**Split:** `{data.get('split', 'unknown')}` | "
            f"**Examples evaluated:** `{data.get('total_examples', 0)}`\n"
            f"- Headline accuracy counts truncated and API/safety-refusal calls as failures "
            "(reported separately). Per-task slices report **95% Wilson CIs** (primary); "
            "**Overall** is the macro-average across tasks with a **10,000-resample cluster "
            "bootstrap 95% CI by `pair_id`**.\n\n"
            f"{banner_note}"
        )

        with gr.Tab("Leaderboard"):
            gr.Dataframe(
                value=build_leaderboard_rows(data),
                headers=[
                    "Rank",
                    "Model",
                    "Provider",
                    "Yupana -> Decimal (95% CI)",
                    "Yupana Simplify (95% CI)",
                    "Decimal Control (95% CI)",
                    "Overall (95% CI)",
                    "Truncated",
                    "Total Tokens",
                ],
                interactive=False,
            )

        with gr.Tab("Paired Analysis (Yupana vs Decimal)"):
            scope_dd = gr.Dropdown(
                choices=["overall", "easy", "medium", "hard"],
                value="overall",
                label="Difficulty scope",
            )
            paired_table = gr.Dataframe(
                value=build_paired_rows(data, "overall"),
                headers=[
                    "Model",
                    "Pairs Completed",
                    "Excluded (Truncated)",
                    "Yupana Acc",
                    "Decimal Acc",
                    "Gap (Y - D)",
                    "Decimal-only Right",
                    "Yupana-only Right",
                    "McNemar exact p",
                ],
                interactive=False,
            )
            scope_dd.change(
                fn=lambda s: build_paired_rows(data, s),
                inputs=scope_dd,
                outputs=paired_table,
            )

        with gr.Tab("Difficulty & Carries"):
            gr.Markdown("### Accuracy by Difficulty Tier (`2x2`, `3x3`, `5x3`)")
            gr.Dataframe(
                value=build_difficulty_rows(data),
                headers=[
                    "Model",
                    "Easy (2x2)",
                    "Medium (3x3)",
                    "Hard (5x3, <=99,999)",
                ],
                interactive=False,
            )
            gr.Markdown("### Accuracy by Column Carries Bin")
            gr.Dataframe(
                value=build_carries_rows(data),
                headers=["Model", "0-1 carries", "2 carries", "3 carries", "4+ carries"],
                interactive=False,
            )

        with gr.Tab("Run Metadata"):
            gr.Dataframe(
                value=build_metadata_rows(data),
                headers=[
                    "Model",
                    "Model ID",
                    "Effective Request Params",
                    "Finish Reason Counts",
                ],
                interactive=False,
            )

    return demo


if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="127.0.0.1", server_port=7860)
