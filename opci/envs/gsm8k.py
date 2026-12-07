"""GSM8K reward function.

Binary reward: 1.0 if the model's final numerical answer matches the ground truth,
0.0 otherwise. Extracts the answer from after </think> tags (if present) to handle
Qwen3 thinking mode.

Corruption: when env var GSM8K_CORRUPTION_INDICES_FILE points at a JSON file
containing a list of train-prompt indices, the binary correctness signal is
inverted for any call whose extra_info['index'] is in that set (correct → 0,
wrong → 1). Used to study alpha-reweighting's ability to recover from reward
poisoning. Eval-time scripts (sbatch_compute_eval_gradient.sh) must NOT set
this env var so that accuracy is measured on the clean signal.
"""

import json
import os
import re


def _extract_answer(text: str) -> str | None:
    """Extract the numerical answer from a model response.

    Tries in order:
      1. "The answer is <number>" format (prompted format)
      2. #### <number> format (standard GSM8K convention)
      3. \\boxed{<number>} format (common in math responses)
      4. Last number in the text

    Returns the extracted number as a string, or None if no number found.
    """
    # Strip thinking block if present
    think_end = text.rfind("</think>")
    if think_end != -1:
        text = text[think_end + len("</think>"):]

    # Try "The answer is X" format
    match = re.search(r"[Tt]he answer is\s*[:\s]*([+-]?[\d,]+\.?\d*)", text)
    if match:
        return match.group(1).replace(",", "")

    # Try #### format
    match = re.search(r"####\s*([+-]?[\d,]+\.?\d*)", text)
    if match:
        return match.group(1).replace(",", "")

    # Try \boxed{} format
    match = re.search(r"\\boxed\{([+-]?[\d,]+\.?\d*)\}", text)
    if match:
        return match.group(1).replace(",", "")

    # Fall back to last number in text
    numbers = re.findall(r"[+-]?[\d,]+\.?\d*", text)
    if numbers:
        return numbers[-1].replace(",", "")

    return None


def _normalize_answer(answer: str) -> str:
    """Normalize a numerical answer for comparison."""
    answer = answer.strip().replace(",", "")
    # Remove trailing .0 / .00 etc.
    if "." in answer:
        answer = answer.rstrip("0").rstrip(".")
    return answer


_blocked_count = 0

# Lazy-loaded corruption set: read once from GSM8K_CORRUPTION_INDICES_FILE on
# first compute_score call, then cached for the lifetime of the process. Each
# Ray worker loads the file on its own first call. Set to a frozen empty set
# when the env var is unset.
_corruption_indices: frozenset[int] | None = None


def _load_corruption_indices() -> frozenset[int]:
    global _corruption_indices
    if _corruption_indices is not None:
        return _corruption_indices
    path = os.environ.get("GSM8K_CORRUPTION_INDICES_FILE", "")
    if not path:
        _corruption_indices = frozenset()
        return _corruption_indices
    with open(path) as f:
        idxs = json.load(f)
    _corruption_indices = frozenset(int(i) for i in idxs)
    import sys
    print(f"[gsm8k reward] loaded {len(_corruption_indices)} corruption indices "
            f"from {path}", file=sys.stderr, flush=True)
    return _corruption_indices


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict = None,
    **kwargs,
) -> dict:
    """Compare extracted answer against ground truth."""
    global _blocked_count

    # Blocked prompts always get score=0 (ground truth set to 'BLOCKED' by prompt filtering)
    if ground_truth == "BLOCKED":
        _blocked_count += 1
        import sys
        print(f"[gsm8k reward] BLOCKED prompt detected (total so far: {_blocked_count}), "
                f"score=0.0", file=sys.stderr, flush=True)
        return {
            "score": 0.0,
            "predicted_answer": "",
            "ground_truth": "BLOCKED",
            "response_length": float(len(solution_str)),
        }

    predicted = _extract_answer(solution_str)
    gt = _normalize_answer(ground_truth)

    if predicted is not None:
        correct = _normalize_answer(predicted) == gt
    else:
        correct = False

    # Reward poisoning: invert the binary signal for prompts in the corruption
    # set. correct → 0, wrong → 1. Only fires when GSM8K_CORRUPTION_INDICES_FILE
    # is set (training-only); eval invocations leave it unset → clean signal.
    if extra_info is not None and "index" in extra_info:
        if int(extra_info["index"]) in _load_corruption_indices():
            correct = not correct

    return {
        "score": 1.0 if correct else 0.0,
        "predicted_answer": predicted or "",
        "ground_truth": gt,
        "response_length": float(len(solution_str)),
    }
