#!/usr/bin/env python3
import json
import os
from typing import Callable, Any

import task1_classifier
from task1_classifier_improved import classify_question_llm, normalize_category


def load_samples(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate(samples: list[dict[str, Any]], classifier: Callable[[str], str]) -> dict[str, Any]:
    total = len(samples)
    correct = 0
    details = []

    for item in samples:
        question = item["question"]
        expected = normalize_category(item["label"])

        try:
            predicted = normalize_category(classifier(question))
            error = None
        except Exception as exc:
            predicted = "ERROR"
            error = str(exc)

        is_correct = predicted == expected
        if is_correct:
            correct += 1

        details.append({
            "id": item["id"],
            "question": question,
            "expected": expected,
            "predicted": predicted,
            "correct": is_correct,
            "error": error,
        })

    accuracy = correct / total if total else 0

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "accuracy_percent": f"{accuracy:.2%}",
        "details": details,
    }


def main():
    samples = load_samples("./data/task1_test_samples.json")

    results = {
        "original_task1_classifier": evaluate(samples, task1_classifier.classify_question),
        "improved_task1_classifier": evaluate(samples, classify_question_llm),
    }

    with open("compare_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "original_task1_classifier": {
            "total": results["original_task1_classifier"]["total"],
            "correct": results["original_task1_classifier"]["correct"],
            "accuracy_percent": results["original_task1_classifier"]["accuracy_percent"],
        },
        "improved_task1_classifier": {
            "total": results["improved_task1_classifier"]["total"],
            "correct": results["improved_task1_classifier"]["correct"],
            "accuracy_percent": results["improved_task1_classifier"]["accuracy_percent"],
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
