"""Multi-digit addition task.

Given two numbers (one 3-digit, one 3-4 digit), compute their sum.
"""

import random

from opci.envs.rlve.tasks.base import extract_answer, normalize_number

TASK_NAME = "addition"
CLUSTER = "arithmetic"
DEFAULT_PARAMS = {"min_a": 100, "max_a": 999, "min_b": 100, "max_b": 9999}


def generate_problem(seed: int, params: dict | None = None) -> dict:
    p = {**DEFAULT_PARAMS, **(params or {})}
    rng = random.Random(seed)
    a = rng.randint(p["min_a"], p["max_a"])
    b = rng.randint(p["min_b"], p["max_b"])
    answer = a + b

    prompt = (
        f"What is {a} + {b}?\n\n"
        "Provide your final answer enclosed in <answer> and </answer> tags."
    )
    return {
        "prompt": prompt,
        "answer": str(answer),
        "config": {"a": a, "b": b, "answer": answer},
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
