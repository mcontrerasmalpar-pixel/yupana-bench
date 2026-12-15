"""Tests for v0.2 prep features: reasoning_effort, v0.2 profile, repeats, error_analysis, verify_submission."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from yupana_bench.evaluate import run_evaluation
from yupana_bench.generate import (
    DIFFICULTIES_V02,
    TASKS_V02_EXTENDED,
    carry_column_positions,
    generate_dataset,
)
from yupana_bench.models import ModelConfig, OpenAICompatibleModel
from yupana_bench.verify_submission import verify_submission
from yupana_bench.yupana import ROWS, decimal_to_yupana, parse_ascii_table


def test_reasoning_effort_sent_and_fallback_on_http_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_REASON_KEY", "sk-test-reason")
    payloads: list[dict[str, Any]] = []

    def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> tuple[int, str]:
        payloads.append(dict(payload))
        if "reasoning_effort" in payload:
            return (
                400,
                '{"error": {"message": "Unsupported parameter: reasoning_effort"}}',
            )
        return 200, json.dumps(
            {
                "choices": [
                    {"message": {"content": "Answer: 42"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            }
        )

    cfg = ModelConfig(
        name="reason-fallback",
        provider="openai",
        model_id="test-model",
        api_key_env="TEST_REASON_KEY",
        reasoning_effort="high",
        max_tokens=256,
    )
    model = OpenAICompatibleModel(cfg, http_post=fake_post, sleep_fn=lambda _: None)
    resp = model.generate("Compute 20 + 22")
    assert resp.text == "Answer: 42"
    assert len(payloads) == 2
    assert payloads[0]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in payloads[1]
    assert "reasoning_effort" not in resp.effective_params


def test_v02_dataset_profile_decimal_to_yupana_and_hard_uniform(tmp_path: Path) -> None:
    manifest = generate_dataset(
        output_dir=tmp_path,
        seed=42,
        train_per_cell=2,
        test_per_cell=3,
        profile="v0.2_extended",
    )
    assert manifest["tasks"] == list(TASKS_V02_EXTENDED)
    assert [d["name"] for d in manifest["difficulties"]] == [
        d.name for d in DIFFICULTIES_V02
    ]

    test_rows = [
        json.loads(l)
        for l in (tmp_path / "test.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    # 4 difficulties x 5 tasks x 3 per cell = 60 rows
    assert len(test_rows) == 60

    d2y_rows = [r for r in test_rows if r["task"] == "decimal_to_yupana"]
    assert len(d2y_rows) == 12
    for row in d2y_rows:
        board, mode = parse_ascii_table(row["answer_board"], strict=True)
        assert mode == "strict"
        assert board == decimal_to_yupana(row["answer"])
        assert f"Decimal number: {row['answer']}" in row["prompt"]

    hu_rows = [r for r in test_rows if r["difficulty"] == "hard_uniform"]
    assert len(hu_rows) == 15
    for row in hu_rows:
        assert row["difficulty_spec"] == "4x3"
        assert len(row["addends"]) == 3
        assert all(1000 <= a <= 9999 for a in row["addends"])

    assert carry_column_positions([3781, 428]) == [10, 100]
    assert carry_column_positions([546, 433]) == []


def test_repeats_variance_and_error_analysis_by_carry_and_row(tmp_path: Path) -> None:
    data_dir = tmp_path / "v02"
    generate_dataset(
        output_dir=data_dir,
        seed=42,
        train_per_cell=2,
        test_per_cell=4,
        profile="v0.2_extended",
    )
    cfg = ModelConfig(
        name="mock-v02",
        provider="mock",
        model_id="mock-v02",
        reasoning_effort="medium",
        mock_seed=11,
    )
    res = run_evaluation(
        dataset_path=data_dir / "test.jsonl",
        configs=[cfg],
        repeats=3,
    )
    m = res["models"][0]
    assert m["effective_params"]["reasoning_effort"] == "medium"
    assert m["repeats_summary"]["k"] == 3
    assert len(m["repeats_summary"]["per_repeat_overall"]) == 3
    assert m["repeats_summary"]["overall_std"] >= 0.0

    # Verify error_analysis by carry column and by board row.
    ea = m["error_analysis"]
    assert len(ea["by_carry_column"]) > 0
    assert set(ea["by_board_row"].keys()) == {str(r) for r in ROWS}
    for row_stats in ea["by_board_row"].values():
        assert row_stats["n_boards"] > 0
        assert 0.0 <= row_stats["row_accuracy"] <= 1.0

    # Verify raw_response and parsed_board logged on board-output tasks.
    board_preds = [
        p for p in m["predictions"] if p["task"] in ("yupana_simplify", "decimal_to_yupana")
    ]
    assert board_preds
    assert all(p["raw_response"] for p in board_preds)
    assert all(p.get("parsed_board") is not None for p in board_preds)


def test_verify_submission_on_v01_leaderboard_and_mismatch() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    report = verify_submission(
        results_path=repo_root / "leaderboard" / "v0.1" / "results.json",
        dataset_path=repo_root / "data" / "test.jsonl",
        predictions_path=repo_root / "leaderboard" / "v0.1" / "predictions_public_test.jsonl",
        sample_size=20,
    )
    assert report["valid"] is True
    assert report["models_count"] == 2
    assert report["sample_checked"] == 20
    assert report["errors"] == []

    bad = verify_submission(
        results_path=repo_root / "leaderboard" / "v0.1" / "results.json",
        expected_sha256="0" * 64,
    )
    assert bad["valid"] is False
    assert any("SHA-256 mismatch" in e for e in bad["errors"])
