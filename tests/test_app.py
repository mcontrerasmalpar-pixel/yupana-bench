"""Tests for app.py (Gradio Space table builders) and Phase 4 artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from yupana_bench.evaluate import run_evaluation
from yupana_bench.generate import generate_dataset
from yupana_bench.models import ModelConfig

import app as leaderboard_app


def test_app_table_builders_from_mock_results(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    generate_dataset(output_dir=data_dir, seed=42, train_per_cell=3, test_per_cell=5)

    results_path = tmp_path / "results.json"
    run_evaluation(
        dataset_path=data_dir / "test.jsonl",
        configs=[
            ModelConfig(name="model-a", provider="mock", model_id="a", mock_seed=1),
            ModelConfig(
                name="model-b",
                provider="mock",
                model_id="b",
                mock_seed=2,
                mock_accuracy={
                    "decimal_to_decimal": 0.6,
                    "yupana_to_decimal": 0.4,
                    "yupana_simplify": 0.2,
                },
            ),
        ],
        output_path=results_path,
        limit=5,
    )

    data, resolved = leaderboard_app.load_results(results_path)
    assert resolved == results_path

    lb_rows = leaderboard_app.build_leaderboard_rows(data)
    assert len(lb_rows) == 2
    assert lb_rows[0][0] == 1
    assert lb_rows[1][0] == 2

    paired_rows = leaderboard_app.build_paired_rows(data, "overall")
    assert len(paired_rows) == 2
    assert len(leaderboard_app.build_difficulty_rows(data)) == 2
    assert len(leaderboard_app.build_carries_rows(data)) == 2
    assert len(leaderboard_app.build_metadata_rows(data)) == 2


def test_kaggle_baseline_notebook_is_valid_nbformat() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_baseline.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5
    code_sources = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    assert "DRY_RUN = True" in code_sources
    assert "evaluate_model_on_rows" in code_sources
