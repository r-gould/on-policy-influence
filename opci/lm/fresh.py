"""Fresh replicate batches for augOnPol: at scheduled early steps, J extra batches sampled from the saved policy
theta_k with the run's own sampling law (same prompts, chat template, temperature, reward function, GRPO advantages
within complete groups), whose on-policy (Pi) estimates are pooled with the realised batch's.

Layout per step k: J batches of P prompts x G rollouts, replicate-major event order [j][prompt][sample]; each keeps its
own token normaliser T_j. Sampling numerics depend on the GPU, so the rollouts are a per-run artifact: saved once
(before any weighting) and reused by every rerun with the same settings."""

import importlib
import json
import os

import numpy as np
import torch

EPS = 1e-6


def parse_schedule(s):
    """'13:8,25:4,38:2' -> {k: J}: J=8 for k in [0, 13), J=4 for [13, 25), J=2 for [25, 38)."""
    out, lo = {}, 0
    for part in s.split(","):
        kmax, j = (int(x) for x in part.split(":"))
        for k in range(lo, kmax):
            if j > 0:
                out[k] = j
        lo = kmax
    return out


def grpo_adv(r, *, std_norm):
    """r: (..., G) rewards -> verl GRPO advantages (r - group mean, / (Bessel std + EPS) if std_norm)."""
    m = r.mean(-1, keepdims=True)
    if not std_norm:
        return r - m
    s = r.std(-1, keepdims=True, ddof=1)
    return np.where(s > 0, (r - m) / (s + EPS), 0.0)


def run_std_norm(raw):
    algo = raw.get("algorithm") or {}
    if algo.get("adv_estimator") != "grpo":
        raise NotImplementedError(f"fresh advantages assume GRPO, run uses {algo.get('adv_estimator')!r}")
    flag = algo.get("norm_adv_by_std_in_grpo")
    if not isinstance(flag, bool):
        raise ValueError(f"run config must set algorithm.norm_adv_by_std_in_grpo, got {flag!r}")
    return flag


def check_advantages(rollout_dir, steps, std_norm, G, tol=1e-4):
    """The realised batches' stored advantages must follow from their scores with grpo_adv (else fresh advantages
    would be computed under a different law)."""
    worst = 0.0
    for k in steps:
        rows = [json.loads(line) for line in open(os.path.join(rollout_dir, f"{k + 1}.jsonl"))]
        p = len(rows) // G
        scores = np.array([r["score"] for r in rows], dtype=np.float64).reshape(p, G)
        lens = np.array([r["response_length"] for r in rows], dtype=np.float64).reshape(p, G)
        stored = np.array([r["advantages"] for r in rows], dtype=np.float64).reshape(p, G)
        ok = lens > 0
        err = np.abs(grpo_adv(scores, std_norm=std_norm)[ok] - stored[ok] / lens[ok])
        worst = max(worst, float(err.max()) if err.size else 0.0)
    if worst > tol:
        raise AssertionError(f"GRPO advantages (std_norm={std_norm}) do not reproduce the stored ones: {worst:.2e}")
    return worst


def _gen_worker(gpu_id, parent_cvd, seed, model_id, lora_rank, chat_kwargs, temperature, max_tokens, ckpt_dir,
                G, task_queue, prompts_by_step, result_queue):
    """One vLLM engine per GPU, pulling steps from a shared queue and swapping in each step's LoRA adapter."""
    import queue as _queue
    _setup_worker_env(gpu_id, parent_cvd, seed)
    try:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        llm = LLM(model=model_id, enable_lora=True, max_lora_rank=lora_rank, max_loras=2, trust_remote_code=True,
                  attention_backend="FLASH_ATTN", max_model_len=2048, seed=seed,
                  gpu_memory_utilization=float(os.environ.get("OPCI_VLLM_GPU_UTIL", "0.25")))
        tok = llm.get_tokenizer()
        while True:
            try:
                task = task_queue.get(timeout=5)
            except _queue.Empty:
                break
            if task is None:
                break
            k, J = task
            formatted = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                 add_generation_prompt=True, **chat_kwargs)
                         for p in prompts_by_step[k]]
            sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens, n=J * G, seed=seed + k)
            adapter = os.path.join(ckpt_dir, f"global_step_{k}", "actor", "lora_adapter")
            outs = llm.generate(formatted, sampling, lora_request=LoRARequest(f"s{k}", k + 1, adapter))
            payload = [{"prompt_ids": tok.encode(formatted[i], add_special_tokens=False),
                        "samples": [{"ids": list(s.token_ids), "text": s.text} for s in out.outputs]}
                       for i, out in enumerate(outs)]
            result_queue.put((gpu_id, k, payload))
        result_queue.put((gpu_id, None, None))
    except Exception as e:
        import traceback
        traceback.print_exc()
        result_queue.put(("error", gpu_id, str(e)))


def _setup_worker_env(gpu_id, parent_cvd, seed):
    """Before any CUDA-touching import: pin the GPU, vLLM's batch-invariant (deterministic) mode, and the training
    workers' determinism settings (verl's enable_full_determinism when verl is installed)."""
    gpus = [g.strip() for g in parent_cvd.split(",")] if parent_cvd else []
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[gpu_id] if gpu_id < len(gpus) else str(gpu_id)
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    os.environ["VLLM_PORT"] = str(20000 + (os.getppid() % 96) * 128 + (gpu_id % 8) * 16)
    try:
        from verl.workers.engine.utils import enable_full_determinism
        enable_full_determinism(seed)
    except ImportError:
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)


def fresh_batches(root, run, config, schedule, seed, n_gpus, *, save_path, env=None, data_files=None,
                  token_norm=True, G=8, log=print):
    """{k: {'history': {token_ids, prompt_lengths, response_lengths}, 'advs': (J, P*G), 'T': (J,), 'rewards'}} for
    the scheduled steps (token weights folded into 'advs' when token_norm). env: reward module name under opci.envs
    ('gsm8k' or 'rlve'), needed only to generate; data_files overrides data.train_files (a local copy)."""
    raw = config["raw"]
    rollout_cfg = raw["actor_rollout_ref"]["rollout"]
    temperature = float(rollout_cfg.get("temperature", 1.0))
    if int(rollout_cfg.get("top_k", -1)) != -1 or float(rollout_cfg.get("top_p", 1.0)) != 1.0:
        raise NotImplementedError("top-k / top-p sampling")
    if int(rollout_cfg.get("n", G)) != G:
        raise NotImplementedError(f"fresh replicates assume {G} rollouts per prompt")
    max_tokens = int(raw["data"].get("max_response_length", 1024))
    train_files = raw["data"]["train_files"]
    std_norm = run_std_norm(raw)
    steps = sorted(schedule)
    check_advantages(os.path.join(root, "rollouts", run), steps, std_norm, G)
    key = {"run": run, "schedule": {int(k): int(J) for k, J in schedule.items()}, "seed": int(seed),
           "std_norm": std_norm, "temperature": temperature, "max_tokens": max_tokens, "train_files": train_files}
    if os.path.exists(save_path):
        saved = torch.load(save_path, weights_only=False)
        if saved.get("key") != key:
            raise RuntimeError(f"{save_path} holds fresh rollouts for other settings; move it to regenerate")
        log(f"  [augonpol] reusing the saved fresh rollouts {save_path}")
        fresh = saved["fresh"]
    else:
        fresh = _generate(root, run, config, schedule, seed, n_gpus, env, data_files or train_files, std_norm,
                          temperature, max_tokens, G, log)
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        tmp = f"{save_path}.tmp{os.getpid()}"
        torch.save({"key": key, "fresh": fresh}, tmp)
        os.replace(tmp, save_path)
        log(f"  [augonpol] fresh rollouts saved to {save_path}")
    if token_norm:
        from ..verl_io import apply_token_norm_fresh
        apply_token_norm_fresh(fresh, raw)
    return {k: {"history": v["history"], "advs": v["advs"], "T": v["T"]} for k, v in fresh.items()}


def _generate(root, run, config, schedule, seed, n_gpus, env, train_files, std_norm, temperature, max_tokens, G, log):
    import pandas as pd
    import torch.multiprocessing as mp
    if env is None:
        raise ValueError("generating fresh rollouts needs env= (the reward module: 'gsm8k' or 'rlve')")
    raw = config["raw"]
    P = int(raw["data"]["train_batch_size"])
    df = pd.read_parquet(train_files)
    steps = sorted(schedule)
    if max(steps) * P + P > len(df):
        raise ValueError("schedule exceeds the training data")
    prompts = {k: [df.iloc[P * k + i]["prompt"][0]["content"] for i in range(P)] for k in steps}
    gts = {k: [df.iloc[P * k + i]["reward_model"]["ground_truth"] for i in range(P)] for k in steps}
    srcs = {k: [df.iloc[P * k + i]["data_source"] for i in range(P)] for k in steps}
    ckpt_dir = os.path.join(root, "checkpoints", run)
    ctx = mp.get_context("spawn")
    rq, tq = ctx.Queue(), ctx.Queue()
    for k in steps:
        tq.put((k, schedule[k]))
    for _ in range(n_gpus):
        tq.put(None)
    procs = [ctx.Process(target=_gen_worker, args=(g, os.environ.get("CUDA_VISIBLE_DEVICES"), seed, config["model_id"],
                                                   config["lora_r"], config["chat_kwargs"], temperature, max_tokens,
                                                   ckpt_dir, G, tq, prompts, rq)) for g in range(n_gpus)]
    for p in procs:
        p.start()
    raw_out, done, errors = {}, 0, []
    while done < n_gpus:
        item = rq.get()
        if item[0] == "error":
            errors.append(item)
            done += 1
        elif item[1] is None:
            done += 1
        else:
            raw_out[item[1]] = item[2]
    for p in procs:
        p.join(timeout=60)
    missing = set(steps) - set(raw_out)
    if missing:
        raise RuntimeError(f"fresh generation incomplete: {len(missing)} steps missing ({errors})")
    reward = importlib.import_module(f"opci.envs.{env}" if env == "gsm8k" else f"opci.envs.{env}.reward")
    fresh = {}
    for k in steps:
        J = schedule[k]
        rewards = np.zeros((P, J * G))
        for i, rec in enumerate(raw_out[k]):
            for s, samp in enumerate(rec["samples"]):
                out = reward.compute_score(srcs[k][i], samp["text"], gts[k][i], extra_info={"index": P * k + i})
                rewards[i, s] = float(out["score"] if isinstance(out, dict) else out)
        r_grp = rewards.reshape(P, J, G).transpose(1, 0, 2)                  # (J, P, G)
        advs = grpo_adv(r_grp, std_norm=std_norm).reshape(J, P * G).astype(np.float32)
        tok, pl, rl = [], [], []
        for j in range(J):
            for rec in raw_out[k]:
                for samp in rec["samples"][j * G:(j + 1) * G]:
                    tok.append(list(rec["prompt_ids"]) + list(samp["ids"]))
                    pl.append(len(rec["prompt_ids"]))
                    rl.append(len(samp["ids"]))
        rl_a = np.array(rl).reshape(J, P * G)
        fresh[k] = {"history": {"token_ids": tok, "prompt_lengths": pl, "response_lengths": rl}, "advs": advs,
                    "T": rl_a.sum(-1).astype(np.float64), "rewards": r_grp.reshape(J, P * G)}
    log(f"  [augonpol] {sum(schedule[k] * P * G for k in steps)} fresh events over {len(steps)} steps")
    return fresh
