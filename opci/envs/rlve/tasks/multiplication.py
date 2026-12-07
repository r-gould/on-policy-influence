"""Two-digit multiplication task."""

import random

from opci.envs.rlve.tasks.base import extract_answer, normalize_number

TASK_NAME = "multiplication"
CLUSTER = "arithmetic"
DEFAULT_PARAMS = {"min_val": 10, "max_val": 99}


def generate_problem(seed: int, params: dict | None = None) -> dict:
    p = {**DEFAULT_PARAMS, **(params or {})}
    rng = random.Random(seed)
    a = rng.randint(p["min_val"], p["max_val"])
    b = rng.randint(p["min_val"], p["max_val"])
    answer = a * b

    prompt = (
        f"What is {a} multiplied by {b}?\n\n"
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
