"""Find minimum task.

Given a list of integers (8-12 elements), find the minimum value.
"""

import random

from opci.envs.rlve.tasks.base import extract_answer, normalize_number

TASK_NAME = "find_min"
CLUSTER = "list"
DEFAULT_PARAMS = {"min_len": 8, "max_len": 12, "min_val": 1, "max_val": 999}


def generate_problem(seed: int, params: dict | None = None) -> dict:
    p = {**DEFAULT_PARAMS, **(params or {})}
    rng = random.Random(seed)
    n = rng.randint(p["min_len"], p["max_len"])
    arr = [rng.randint(p["min_val"], p["max_val"]) for _ in range(n)]
    answer = min(arr)

    arr_str = ", ".join(str(x) for x in arr)

    prompt = (
        f"What is the minimum value in the following list? [{arr_str}]\n\n"
        "Provide your final answer enclosed in <answer> and </answer> tags."
    )
    return {
        "prompt": prompt,
        "answer": str(answer),
        "config": {"arr": arr, "answer": answer},
    }


def verify_answer(response: str, config: dict) -> dict:
    extracted = extract_answer(response)
    if extracted is None:
        return {"score": 0.0, "predicted": None, "expected": str(config["answer"])}

    correct = normalize_number(extracted) == normalize_number(str(config["answer"]))
    return {
        "score": 1.0 if correct else 0.0,
        "predicted": extracted,
        "expected": str(config["answer"]),
    }


TASK = {
    "name": TASK_NAME,
    "cluster": CLUSTER,
    "default_params": DEFAULT_PARAMS,
    "generate_problem": generate_problem,
    "verify_answer": verify_answer,
}
