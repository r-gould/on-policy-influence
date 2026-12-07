"""Reverse string task.

Given a short word, reverse it character by character.
"""

import random
import string

from opci.envs.rlve.tasks.base import extract_answer

TASK_NAME = "reverse_string"
CLUSTER = "string"
DEFAULT_PARAMS = {"min_len": 4, "max_len": 8}

# Common short words for variety
_WORD_POOL = [
    "apple", "brain", "cloud", "dance", "eagle", "flame", "grape", "house",
    "ivory", "joker", "kneel", "lemon", "mango", "nerve", "ocean", "piano",
    "queen", "river", "stone", "table", "unity", "voice", "water", "xenon",
    "yacht", "zebra", "amber", "badge", "candy", "delta", "elbow", "frost",
    "globe", "honey", "index", "judge", "karma", "lunar", "melon", "noble",
    "orbit", "pearl", "quilt", "robin", "solar", "torch", "ultra", "vivid",
    "wheat", "youth", "blend", "charm", "drift", "ember", "flint", "grasp",
    "haste", "irony", "joint", "knack", "logic", "maple", "nexus", "olive",
    "plumb", "quest", "reign", "swirl", "tiger", "usher", "vigor", "wrist",
]


def generate_problem(seed: int, params: dict | None = None) -> dict:
    p = {**DEFAULT_PARAMS, **(params or {})}
    rng = random.Random(seed)

    # Pick a word from pool or generate random letters
    if rng.random() < 0.7 and _WORD_POOL:
        word = rng.choice(_WORD_POOL)
    else:
        length = rng.randint(p["min_len"], p["max_len"])
        word = "".join(rng.choice(string.ascii_lowercase) for _ in range(length))

    answer = word[::-1]

    prompt = (
        f'What is the reverse of the string "{word}"?\n\n'
        "Provide your final answer enclosed in <answer> and </answer> tags."
    )
    return {
        "prompt": prompt,
        "answer": answer,
        "config": {"word": word, "answer": answer},
    }


def verify_answer(response: str, config: dict) -> dict:
    extracted = extract_answer(response)
    if extracted is None:
        return {"score": 0.0, "predicted": None, "expected": config["answer"]}

    correct = extracted.strip().lower() == config["answer"].lower()
    return {
        "score": 1.0 if correct else 0.0,
        "predicted": extracted.strip(),
        "expected": config["answer"],
    }


TASK = {
    "name": TASK_NAME,
    "cluster": CLUSTER,
    "default_params": DEFAULT_PARAMS,
    "generate_problem": generate_problem,
    "verify_answer": verify_answer,
}
