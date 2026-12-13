"""Tests for yupana_bench.models and yupana_bench.evaluate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from yupana_bench.evaluate import (
    apply_limit,
    carries_bin,
    cluster_bootstrap_overall_ci,
    compare_public_vs_private,
    compute_paired_analysis,
    evaluate_model_on_rows,
    mcnemar_exact_p,
    parse_integer_answer,
    parse_yupana_answer,
    run_evaluation,
    wilson_ci,
)
from yupana_bench.generate import generate_dataset
from yupana_bench.models import (
    AnthropicModel,
    BaseModel,
    MockModel,
    ModelConfig,
    ModelResponse,
    OpenAICompatibleModel,
)
from yupana_bench.yupana import SERIALIZATION_COUNTS, SERIALIZATION_O, decimal_to_yupana


@pytest.mark.parametrize(
    ("text", "expected_val", "expected_mode"),
    [
        ("Step 1...\nAnswer: 979", 979, "answer_line"),
        ("Let's add:\n**Answer:** 69,919.", 69919, "answer_line"),
        ("Answer: 100\nWait, let me redo it.\nAnswer: 4209", 4209, "answer_line"),
        ("The final sum is 1,234.", 1234, "fallback_last_int"),
        ("No numbers here at all.", None, "unparseable"),
        ("Only unicode superscript ² here.", None, "unparseable"),
    ],
)
def test_parse_integer_answer(
    text: str, expected_val: int | None, expected_mode: str
) -> None:
    val, mode = parse_integer_answer(text)
    assert val == expected_val
    assert mode == expected_mode


def test_parse_yupana_answer_strict_lenient_and_fallback() -> None:
    board = decimal_to_yupana(4209)
    strict_text = f"Steps...\nAnswer:\n{board.to_ascii(SERIALIZATION_COUNTS)}"
    parsed, mode = parse_yupana_answer(strict_text, serialization=SERIALIZATION_COUNTS)
    assert parsed == board
    assert mode == "answer_block_strict"

    # Lenient fallback inside Answer block (o-format when counts expected).
    lenient_text = f"Answer:\n{board.to_ascii(SERIALIZATION_O)}"
    parsed2, mode2 = parse_yupana_answer(lenient_text, serialization=SERIALIZATION_COUNTS)
    assert parsed2 == board
    assert mode2 == "answer_block_lenient"

    # Fallback when Answer: marker is omitted.
    no_marker = f"Here is the board:\n{board.to_ascii(SERIALIZATION_COUNTS)}"
    parsed3, mode3 = parse_yupana_answer(no_marker, serialization=SERIALIZATION_COUNTS)
    assert parsed3 == board
    assert mode3 == "fallback_strict"

    # Unparseable.
    parsed4, mode4 = parse_yupana_answer("I cannot solve this.", serialization=SERIALIZATION_COUNTS)
    assert parsed4 is None
    assert mode4 == "unparseable"


def test_wilson_ci_carries_bin_and_mcnemar() -> None:
    assert wilson_ci(0, 0) == (None, None)
    lo, hi = wilson_ci(50, 100)
    assert lo is not None and hi is not None
    assert 0.40 < lo < 0.50 < hi < 0.60

    lo_perfect, hi_perfect = wilson_ci(10, 10)
    assert lo_perfect is not None and hi_perfect == 1.0
    assert 0.70 < lo_perfect < 1.0

    assert carries_bin(0) == "0-1"
    assert carries_bin(1) == "0-1"
    assert carries_bin(2) == "2"
    assert carries_bin(3) == "3"
    assert carries_bin(4) == "4+"
    assert carries_bin(7) == "4+"

    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(10, 0) < 0.005


def test_openai_adapter_retries_and_temperature_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_OPENAI_KEY", "sk-test-123")
    calls: list[dict[str, Any]] = []

    def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> tuple[int, str]:
        calls.append({"url": url, "headers": headers, "payload": dict(payload)})
        # Call 1: transient 429 rate limit.
        if len(calls) == 1:
            return 429, '{"error": {"message": "Rate limit exceeded"}}'
        # Call 2: 400 rejecting temperature (e.g. reasoning model).
        if len(calls) == 2:
            return 400, '{"error": {"message": "Unsupported parameter: temperature"}}'
        # Call 3+: succeeds without temperature.
        return 200, json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": "Answer: 42"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            }
        )

    cfg = ModelConfig(
        name="reasoning-test",
        provider="openai",
        model_id="o3-mini",
        base_url="https://example.invalid/v1",
        api_key_env="TEST_OPENAI_KEY",
        temperature=0.0,
        max_tokens=1024,
        max_retries=3,
    )
    model = OpenAICompatibleModel(cfg, http_post=fake_post, sleep_fn=lambda _: None)

    resp1 = model.generate("Compute 20 + 22")
    assert resp1.text == "Answer: 42"
    assert resp1.finish_reason == "stop"
    assert not resp1.is_truncated
    assert "temperature" not in resp1.effective_params
    assert resp1.effective_params["max_tokens"] == 1024
    assert len(calls) == 3
    assert "temperature" in calls[0]["payload"]
    assert "temperature" not in calls[2]["payload"]
    assert calls[2]["url"] == "https://example.invalid/v1/chat/completions"

    # Subsequent call should immediately omit temperature without triggering another 400.
    resp2 = model.generate("Compute 1 + 1")
    assert len(calls) == 4
    assert "temperature" not in calls[3]["payload"]
    assert "temperature" not in resp2.effective_params


def test_openai_adapter_max_completion_tokens_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_OPENAI_KEY", "sk-test-456")
    payloads: list[dict[str, Any]] = []

    def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> tuple[int, str]:
        payloads.append(dict(payload))
        if "max_tokens" in payload:
            return (
                400,
                '{"error": {"message": "Unsupported parameter: max_tokens. Use max_completion_tokens instead."}}',
            )
        return 200, json.dumps(
            {
                "choices": [
                    {"message": {"content": "Answer: 7"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            }
        )

    cfg = ModelConfig(
        name="o4-test",
        provider="openai",
        model_id="o4-mini",
        api_key_env="TEST_OPENAI_KEY",
        temperature=None,
        max_tokens=256,
    )
    model = OpenAICompatibleModel(cfg, http_post=fake_post, sleep_fn=lambda _: None)
    resp = model.generate("Compute 3 + 4")
    assert resp.text == "Answer: 7"
    assert resp.effective_params["max_completion_tokens"] == 256
    assert "max_tokens" not in resp.effective_params
    assert len(payloads) == 2
    assert "max_completion_tokens" in payloads[1]


def test_anthropic_adapter_truncation_and_missing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MISSING_ANTHROPIC_KEY", raising=False)
    cfg = ModelConfig(
        name="claude-test",
        provider="anthropic",
        model_id="claude-3-5-sonnet-latest",
        api_key_env="MISSING_ANTHROPIC_KEY",
        max_tokens=128,
    )
    model = AnthropicModel(cfg, sleep_fn=lambda _: None)
    with pytest.raises(RuntimeError, match="Missing API key"):
        model.generate("hello")

    monkeypatch.setenv("MISSING_ANTHROPIC_KEY", "sk-ant-test")

    def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
    ) -> tuple[int, str]:
        assert url.endswith("/messages")
        assert headers["x-api-key"] == "sk-ant-test"
        return 200, json.dumps(
            {
                "content": [{"type": "text", "text": "Working on row 1..."}],
                "stop_reason": "max_tokens",
                "usage": {"input_tokens": 80, "output_tokens": 128},
            }
        )

    model2 = AnthropicModel(cfg, http_post=fake_post, sleep_fn=lambda _: None)
    resp = model2.generate("hello")
    assert resp.finish_reason == "max_tokens"
    assert resp.is_truncated


class _ScriptedModel(BaseModel):
    """Helper model returning scripted (text, finish_reason) per prompt."""

    def __init__(self, responses: list[tuple[str, str]]) -> None:
        super().__init__(
            ModelConfig(name="scripted", provider="mock", model_id="scripted")
        )
        self._responses = list(responses)
        self._idx = 0

    def generate(self, prompt: str) -> ModelResponse:
        text, finish_reason = self._responses[self._idx]
        self._idx += 1
        return ModelResponse(
            text=text,
            finish_reason=finish_reason,
            input_tokens=10,
            output_tokens=5,
            effective_params={"model": "scripted", "max_tokens": 64},
        )


def test_truncation_counted_separately_and_paired_mcnemar() -> None:
    # 3 pairs (pair-0, pair-1, pair-2) x 2 tasks (yupana_to_decimal, decimal_to_decimal):
    # - pair-0: decimal correct, yupana wrong  -> decimal_only_correct += 1
    # - pair-1: decimal correct, yupana correct -> both_correct += 1
    # - pair-2: decimal correct, yupana TRUNCATED -> excluded from paired completed,
    #           and yupana truncated is NOT counted as wrong!
    rows = [
        {"id": "0-y", "pair_id": "p0", "task": "yupana_to_decimal", "representation": "yupana", "difficulty": "easy", "carries": 0, "answer": 30, "prompt": "p"},
        {"id": "0-d", "pair_id": "p0", "task": "decimal_to_decimal", "representation": "decimal", "difficulty": "easy", "carries": 0, "answer": 30, "prompt": "p"},
        {"id": "1-y", "pair_id": "p1", "task": "yupana_to_decimal", "representation": "yupana", "difficulty": "easy", "carries": 2, "answer": 40, "prompt": "p"},
        {"id": "1-d", "pair_id": "p1", "task": "decimal_to_decimal", "representation": "decimal", "difficulty": "easy", "carries": 2, "answer": 40, "prompt": "p"},
        {"id": "2-y", "pair_id": "p2", "task": "yupana_to_decimal", "representation": "yupana", "difficulty": "easy", "carries": 4, "answer": 50, "prompt": "p"},
        {"id": "2-d", "pair_id": "p2", "task": "decimal_to_decimal", "representation": "decimal", "difficulty": "easy", "carries": 4, "answer": 50, "prompt": "p"},
    ]
    model = _ScriptedModel(
        [
            ("Answer: 999", "stop"),       # p0 yupana wrong
            ("Answer: 30", "stop"),        # p0 decimal correct
            ("Answer: 40", "stop"),        # p1 yupana correct
            ("Answer: 40", "stop"),        # p1 decimal correct
            ("Still thinking...", "length"),  # p2 yupana truncated
            ("Answer: 50", "stop"),        # p2 decimal correct
        ]
    )
    res = evaluate_model_on_rows(model, rows)

    y_slice = res["by_task"]["yupana_to_decimal"]
    assert y_slice["n"] == 3
    assert y_slice["n_truncated"] == 1
    assert y_slice["n_completed"] == 2
    assert y_slice["n_correct"] == 1
    assert y_slice["n_wrong"] == 1
    # Headline accuracy counts truncated as failure (1/3); completed_accuracy is 1/2.
    assert y_slice["accuracy"] == round(1 / 3, 6)
    assert y_slice["completed_accuracy"] == 0.5

    paired = res["paired_yupana_vs_decimal"]["overall"]
    assert paired["n_pairs_total"] == 3
    assert paired["n_pairs_completed"] == 2
    assert paired["n_pairs_excluded_truncated"] == 1
    assert paired["both_correct"] == 1
    assert paired["decimal_only_correct"] == 1
    assert paired["yupana_only_correct"] == 0
    assert paired["both_wrong"] == 0
    assert paired["accuracy_gap"] == -0.5

    # Carry bins check.
    assert set(res["by_carries_bin"].keys()) == {"0-1", "2", "4+"}


def test_limit_dry_run_and_mock_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    generate_dataset(output_dir=data_dir, seed=42, train_per_cell=5, test_per_cell=12)
    test_path = data_dir / "test.jsonl"

    # Dry run must work with NO API keys set and make zero network calls.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    api_configs = [
        ModelConfig(name="gpt-4o-mini", provider="openai", model_id="gpt-4o-mini", max_tokens=512),
        ModelConfig(name="claude-sonnet", provider="anthropic", model_id="claude-3-5-sonnet-latest", max_tokens=1024),
    ]
    dry = run_evaluation(
        dataset_path=test_path,
        configs=api_configs,
        limit=5,
        dry_run=True,
    )
    assert dry["dry_run"] is True
    # 3 difficulties x 3 tasks x 5 limit = 45 rows selected per model -> 90 total calls.
    assert dry["dataset_rows_selected"] == 45
    assert dry["total_api_calls"] == 90
    assert dry["total_estimated_cost_usd"][1] > dry["total_estimated_cost_usd"][0] > 0

    # MockModel end-to-end run writing results.json with LF newlines.
    out_path = tmp_path / "results" / "results.json"
    mock_cfg = ModelConfig(
        name="mock-e2e",
        provider="mock",
        model_id="mock-v1",
        max_tokens=512,
        mock_seed=77,
        mock_accuracy={
            "decimal_to_decimal": 1.0,
            "yupana_to_decimal": 0.7,
            "yupana_simplify": 0.6,
        },
        mock_truncate_rate=0.1,
    )
    results = run_evaluation(
        dataset_path=test_path,
        configs=[mock_cfg],
        output_path=out_path,
        limit=10,
        dry_run=False,
    )
    assert out_path.exists()
    assert b"\r\n" not in out_path.read_bytes()
    assert results["total_examples"] == 90

    m = results["models"][0]
    assert m["overall"]["n"] == 90
    assert m["overall"]["n_completed"] + m["overall"]["n_truncated"] == 90
    lo, hi = m["overall"]["ci_95"]
    assert 0.0 <= lo <= m["overall"]["accuracy"] <= hi <= 1.0
    assert m["paired_yupana_vs_decimal"]["overall"]["n_pairs_total"] == 30
    assert set(m["by_task"].keys()) == {
        "decimal_to_decimal",
        "yupana_to_decimal",
        "yupana_simplify",
    }

    # Concurrent workers preserve row count and ordering.
    concurrent_res = run_evaluation(
        dataset_path=test_path,
        configs=[mock_cfg],
        limit=5,
        workers=4,
    )
    assert concurrent_res["total_examples"] == 45
    assert len(concurrent_res["models"][0]["predictions"]) == 45
    assert concurrent_res["models"][0]["overall"]["ci_method"] == "cluster_bootstrap_pair_id_10000"


def test_cluster_bootstrap_overall_ci() -> None:
    assert cluster_bootstrap_overall_ci([]) == (None, None)

    # 30 uniform pair_id clusters across 3 tasks: deterministic with same seed.
    records: list[dict[str, Any]] = []
    for i in range(30):
        pid = f"test-easy-{i:04d}"
        records.append({"id": f"{pid}-d", "pair_id": pid, "task": "decimal_to_decimal", "status": "correct"})
        records.append({"id": f"{pid}-y", "pair_id": pid, "task": "yupana_to_decimal", "status": "correct" if i < 24 else "wrong"})
        records.append({"id": f"{pid}-s", "pair_id": pid, "task": "yupana_simplify", "status": "correct" if i < 15 else "wrong"})

    lo1, hi1 = cluster_bootstrap_overall_ci(records, n_resamples=2000, seed=0)
    lo2, hi2 = cluster_bootstrap_overall_ci(records, n_resamples=2000, seed=0)
    assert (lo1, hi1) == (lo2, hi2)
    assert lo1 is not None and hi1 is not None
    expected_macro = (1.0 + 0.8 + 0.5) / 3.0
    assert 0.0 <= lo1 < expected_macro < hi1 <= 1.0

    # Non-uniform clusters (missing one task in a cluster) still compute valid bounds.
    lo_nu, hi_nu = cluster_bootstrap_overall_ci(records[:-1], n_resamples=500, seed=7)
    assert lo_nu is not None and hi_nu is not None
    assert 0.0 <= lo_nu <= hi_nu <= 1.0


def test_compare_public_vs_private_and_cli_dry_run(tmp_path: Path) -> None:
    priv_dir = tmp_path / "priv_data"
    generate_dataset(
        output_dir=priv_dir,
        seed=42,
        private_test_seed=12345,
        train_per_cell=3,
        test_per_cell=5,
    )
    mock_cfg = ModelConfig(
        name="mock-cmp",
        provider="mock",
        model_id="mock-v1",
        max_tokens=512,
        mock_seed=77,
    )
    pub_res = run_evaluation(
        dataset_path=priv_dir / "test.jsonl", configs=[mock_cfg], limit=5
    )
    priv_res = run_evaluation(
        dataset_path=priv_dir / "private_test.jsonl", configs=[mock_cfg], limit=5
    )
    cmp = compare_public_vs_private(pub_res, priv_res)
    assert len(cmp["models"]) == 1
    entry = cmp["models"][0]
    assert entry["name"] == "mock-cmp"
    assert entry["delta_private_minus_public"] == round(
        entry["private_overall_accuracy"] - entry["public_overall_accuracy"], 6
    )
    assert set(entry["by_task"].keys()) == {
        "decimal_to_decimal",
        "yupana_to_decimal",
        "yupana_simplify",
    }
