"""Mixed RLVE reward function.

Dispatches to the correct sub-environment's verify_answer based on
extra_info["sub_env"].
"""

import json

from opci.envs.rlve.tasks import ALL_TASKS


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict = None,
    **kwargs,
) -> dict:
    """Dispatch reward computation to the correct task verifier."""
    if extra_info is None:
        extra_info = {}

    sub_env = extra_info.get("sub_env")
    if sub_env is None:
        # Try to recover from ground_truth (JSON-encoded config)
        try:
            cfg = json.loads(ground_truth)
            sub_env = cfg.get("sub_env")
        except (json.JSONDecodeError, TypeError):
            pass

    if sub_env not in ALL_TASKS:
        return {"score": 0.0, "sub_env": sub_env or "unknown"}

    task = ALL_TASKS[sub_env]
    task_config = extra_info.get("task_config", {})
    # task_config may be JSON-serialized string (from parquet) or dict
    if isinstance(task_config, str):
        try:
            task_config = json.loads(task_config)
        except (json.JSONDecodeError, TypeError):
            task_config = {}
    if not task_config and ground_truth:
        try:
            cfg = json.loads(ground_truth)
            task_config = cfg.get("task_config", cfg)
            if isinstance(task_config, str):
                task_config = json.loads(task_config)
        except (json.JSONDecodeError, TypeError):
            pass

    result = task["verify_answer"](solution_str, task_config)

    # Only return fields that are safe for veRL's metric processing:
    # - "score" (float): the reward
    # - "sub_env" (str): task identifier (written to rollout JSONL)
    # - "acc" (float): binary accuracy for logging
    # Avoid returning None values or non-numeric fields that would
    # break np.mean in process_validation_metrics.
    return {
        "score": float(result["score"]),
        "sub_env": sub_env,
        "acc": float(result["score"]),
    }
