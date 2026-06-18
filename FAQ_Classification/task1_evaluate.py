#!/usr/bin/env python3
"""Evaluate old-vs-improved classifier behavior on labeled samples.

Default mode uses deterministic mocks so the evaluation is reproducible without API keys.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from task1_classifier_improved import classify_question_llm, normalize_category, baseline_mock
from task1_classifier import batch_classify

def load_samples(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("samples must be a JSON array")
    return data


def evaluate(samples: list[dict[str, Any]], classifier) -> dict[str, Any]:
    rows = []
    correct = 0
    for item in samples:
        pred = normalize_category(classifier(item["question"]))
        ok = pred == item["label"]
        correct += int(ok)
        rows.append(
            {
                "id": item.get("id"),
                "question": item["question"],
                "label": item["label"],
                "predicted": pred,
                "correct": ok,
            }
        )
    total = len(samples)
    return {"accuracy": correct / total if total else 0.0, "correct": correct, "total": total, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate task1 classifier")
    parser.add_argument("--samples", default="./data/task1_test_samples.json")
    parser.add_argument("--output", default="./Result/task1_eval_results.json")
    args = parser.parse_args()

    samples = load_samples(args.samples)
    results = {
        "baseline_mock": evaluate(samples, batch_classify()),
        "improved_mock": evaluate(samples, classify_question_llm),
        "note": "Mock evaluation is deterministic and does not call an external LLM API.",
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    for name in ("baseline_mock", "improved_mock"):
        r = results[name]
        print(f"{name}: {r['correct']}/{r['total']} = {r['accuracy']:.2%}")
    print(f"saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
