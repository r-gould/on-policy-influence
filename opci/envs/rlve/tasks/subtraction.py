"""Multi-digit subtraction task.

Given two numbers A and B where A > B, compute A - B.
"""

import random

from opci.envs.rlve.tasks.base import extract_answer, normalize_number

TASK_NAME = "subtraction"
CLUSTER = "arithmetic"
DEFAULT_PARAMS = {"min_val": 100, "max_val": 9999}


def generate_problem(seed: int, params: dict | None = None) -> dict:
    p = {**DEFAULT_PARAMS, **(params or {})}
    rng = random.Random(seed)
    a = rng.randint(p["min_val"], p["max_val"])
    b = rng.randint(p["min_val"], p["max_val"])
    # Ensure a > b
    if a < b:
        a, b = b, a
    answer = a - b

    prompt = (
        f"What is {a} - {b}?\n\n"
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
