"""Sorting task.

Given a list of integers (5-8 elements), sort them in ascending order.
"""

import random

from opci.envs.rlve.tasks.base import extract_answer

TASK_NAME = "sorting"
CLUSTER = "list"
DEFAULT_PARAMS = {"min_len": 5, "max_len": 8, "min_val": 1, "max_val": 99}


def generate_problem(seed: int, params: dict | None = None) -> dict:
    p = {**DEFAULT_PARAMS, **(params or {})}
    rng = random.Random(seed)
    n = rng.randint(p["min_len"], p["max_len"])
    arr = [rng.randint(p["min_val"], p["max_val"]) for _ in range(n)]
    answer = sorted(arr)

    arr_str = ", ".join(str(x) for x in arr)
    answer_str = " ".join(str(x) for x in answer)

    prompt = (
        f"Sort the following list of numbers in ascending order: [{arr_str}]\n\n"
        "Provide your answer as space-separated numbers enclosed in <answer> and </answer> tags. "
        "For example: <answer>1 3 5 7</answer>"
    )
    return {
        "prompt": prompt,
        "answer": answer_str,
        "config": {"arr": arr, "answer": answer},
    }


def verify_answer(response: str, config: dict) -> dict:
    extracted = extract_answer(response)
    expected = config["answer"]
    expected_str = " ".join(str(x) for x in expected)

    if extracted is None:
        return {"score": 0.0, "predicted": None, "expected": expected_str}

    # Parse the answer: space or comma separated numbers
    try:
        predicted = [int(x.strip()) for x in extracted.replace(",", " ").split() if x.strip()]
    except ValueError:
        return {"score": 0.0, "predicted": extracted, "expected": expected_str}

    correct = predicted == expected
    return {
        "score": 1.0 if correct else 0.0,
        "predicted": " ".join(str(x) for x in predicted),
        "expected": expected_str,
    }


TASK = {
    "name": TASK_NAME,
    "cluster": CLUSTER,
    "default_params": DEFAULT_PARAMS,
    "generate_problem": generate_problem,
    "verify_answer": verify_answer,
}
