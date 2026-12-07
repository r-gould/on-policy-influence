"""Count character occurrences task.

Given a word and a target character, count how many times the character appears.
"""

import random
import string

from opci.envs.rlve.tasks.base import extract_answer, normalize_number

TASK_NAME = "count_char"
CLUSTER = "string"
DEFAULT_PARAMS = {"min_len": 6, "max_len": 12}

# Words with repeated letters for interesting counting
_WORD_POOL = [
    "banana", "mississippi", "committee", "Tennessee", "bookkeeper", "balloon",
    "assessment", "occurrence", "broccoli", "cappuccino", "millennium", "parallel",
    "possession", "successful", "volleyball", "accommodate", "exaggerate",
    "necessary", "recommend", "tomorrow", "different", "beginning", "eppelin",
    "happiness", "butterfly", "pineapple", "strawberry", "blueberry", "raspberry",
    "watermelon", "crocodile", "alligator", "elephant", "hippopotamus",
]


def generate_problem(seed: int, params: dict | None = None) -> dict:
    p = {**DEFAULT_PARAMS, **(params or {})}
    rng = random.Random(seed)

    # Pick a word
    if rng.random() < 0.8 and _WORD_POOL:
        word = rng.choice(_WORD_POOL).lower()
    else:
        length = rng.randint(p["min_len"], p["max_len"])
        word = "".join(rng.choice(string.ascii_lowercase) for _ in range(length))

    # Pick a target character that appears in the word
    chars_in_word = list(set(word))
    target_char = rng.choice(chars_in_word)
    answer = word.count(target_char)

    prompt = (
        f'How many times does the letter "{target_char}" appear in the word "{word}"?\n\n'
        "Provide your final answer enclosed in <answer> and </answer> tags."
    )
    return {
        "prompt": prompt,
        "answer": str(answer),
        "config": {"word": word, "target_char": target_char, "answer": answer},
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
