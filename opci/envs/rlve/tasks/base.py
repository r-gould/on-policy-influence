"""Shared utilities for RLVE task adapters."""

import re


def extract_answer(response: str) -> str | None:
    """Extract the answer from a model response.

    Handles Qwen3 thinking mode: strips <think>...</think> block first,
    then looks for <answer>...</answer> tags.
    """
    # Strip thinking block if present
    think_end = response.rfind("</think>")
    if think_end != -1:
        response = response[think_end + len("</think>"):]

    # Look for <answer>...</answer> tags (take the last one)
    matches = re.findall(r"<answer>(.*?)</answer>", response, re.DOTALL)
    if matches:
        return matches[-1].strip()

    # Fallback: try to find a number after common answer patterns
    match = re.search(r"[Tt]he answer is\s*[:\s]*([+-]?\d[\d,]*\.?\d*)", response)
    if match:
        return match.group(1).replace(",", "")

    return None


def normalize_number(s: str) -> str:
    """Normalize a numerical answer string for comparison."""
    s = s.strip().replace(",", "").replace(" ", "")
    # Remove trailing .0
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s
