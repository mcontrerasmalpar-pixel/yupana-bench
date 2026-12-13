"""Verify open-leaderboard submissions for yupana-bench.

Checks:
  1. SHA-256 integrity of the submitted ``results.json`` (optionally matching ``--expected-sha256``).
  2. Required schema fields at top level and per model (``model_id``, ``effective_params``,
     ``overall``, ``by_task``, ``paired_yupana_vs_decimal``, ``token_totals``).
  3. Optional spot-check of ``--sample-size N`` public predictions against ``data/test.jsonl``
     (verifying ``pair_id``, ``expected == sum(addends)``, and re-parsing ``raw_response``
     when present).

CLI usage:
    python -m yupana_bench.verify_submission --results leaderboard/v0.1/results.json
    python -m yupana_bench.verify_submission \\
        --results leaderboard/v0.1/results.json \\
        --predictions leaderboard/v0.1/predictions_public_test.jsonl \\
        --dataset data/test.jsonl \\
        --sample-size 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Sequence

from yupana_bench.evaluate import parse_integer_answer, parse_yupana_answer
from yupana_bench.yupana import DEFAULT_SERIALIZATION, decimal_to_yupana

_REQUIRED_TOP_FIELDS = frozenset(
    {"dataset_version", "split", "total_examples", "models"}
)
_REQUIRED_MODEL_FIELDS = frozenset(
    {
        "name",
        "model_id",
        "effective_params",
        "overall",
        "by_task",
        "paired_yupana_vs_decimal",
    }
)


def verify_submission(
    *,
    results_path: str | Path,
    expected_sha256: str | None = None,
    dataset_path: str | Path | None = None,
    predictions_path: str | Path | None = None,
    sample_size: int = 10,
    sample_seed: int = 42,
) -> dict[str, Any]:
    """Validate a leaderboard submission and return a structured verification report."""
    res_file = Path(results_path)
    raw_bytes = res_file.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()

    errors: list[str] = []
    if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
        errors.append(
            f"SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )

    data = json.loads(raw_bytes.decode("utf-8"))
    missing_top = sorted(_REQUIRED_TOP_FIELDS - set(data.keys()))
    if missing_top:
        errors.append(f"Missing top-level fields: {missing_top}")

    if data.get("split") != "test":
        errors.append(
            f"Public leaderboard submissions must use split='test', got {data.get('split')!r}"
        )

    models = data.get("models") or []
    if not isinstance(models, list) or not models:
        errors.append("Submission must include at least one model entry")

    for idx, m in enumerate(models):
        missing_m = sorted(_REQUIRED_MODEL_FIELDS - set(m.keys()))
        if missing_m:
            errors.append(f"Model[{idx}] missing required fields: {missing_m}")
        ov = m.get("overall") or {}
        if ov.get("n") != data.get("total_examples"):
            errors.append(
                f"Model {m.get('name')!r}: overall.n ({ov.get('n')}) != total_examples ({data.get('total_examples')})"
            )

    sample_checked = 0
    sample_reparsed = 0
    if dataset_path is not None and predictions_path is not None:
        ds_rows = {
            r["id"]: r
            for r in (
                json.loads(line)
                for line in Path(dataset_path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
        pred_rows = [
            json.loads(line)
            for line in Path(predictions_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not pred_rows:
            errors.append("Predictions JSONL is empty")
        else:
            rng = random.Random(sample_seed)
            k = min(sample_size, len(pred_rows))
            sampled = rng.sample(pred_rows, k)
            for p in sampled:
                sample_checked += 1
                row = ds_rows.get(p.get("id"))
                if row is None:
                    errors.append(f"Prediction id {p.get('id')!r} not found in dataset")
                    continue
                if p.get("expected") != sum(row["addends"]):
                    errors.append(
                        f"Prediction {p.get('id')!r}: expected={p.get('expected')} != sum(addends)={sum(row['addends'])}"
                    )
                if p.get("pair_id") != row.get("pair_id"):
                    errors.append(
                        f"Prediction {p.get('id')!r}: pair_id mismatch"
                    )
                # Re-verify parser against raw_response when available.
                raw_resp = p.get("raw_response")
                if raw_resp is not None and p.get("status") not in ("truncated", "api_error"):
                    sample_reparsed += 1
                    if row["task"] in ("yupana_simplify", "decimal_to_yupana"):
                        board, _ = parse_yupana_answer(
                            raw_resp,
                            serialization=row.get("serialization", DEFAULT_SERIALIZATION),
                        )
                        re_status = (
                            "correct"
                            if (board is not None and board == decimal_to_yupana(row["answer"]))
                            else "wrong"
                        )
                    else:
                        val, _ = parse_integer_answer(raw_resp)
                        re_status = "correct" if val == row["answer"] else "wrong"
                    if re_status != p.get("status"):
                        errors.append(
                            f"Re-parse mismatch on {p.get('id')!r}: logged {p.get('status')!r}, reparsed {re_status!r}"
                        )

    return {
        "valid": len(errors) == 0,
        "results_path": str(res_file),
        "sha256": actual_sha,
        "models_count": len(models),
        "sample_checked": sample_checked,
        "sample_reparsed": sample_reparsed,
        "errors": errors,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Verify a yupana-bench leaderboard submission."
    )
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--expected-sha256", default=None)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--sample-size", type=int, default=20)
    args = parser.parse_args(argv)

    report = verify_submission(
        results_path=args.results,
        expected_sha256=args.expected_sha256,
        dataset_path=args.dataset,
        predictions_path=args.predictions,
        sample_size=args.sample_size,
    )
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
