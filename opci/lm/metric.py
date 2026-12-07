"""The metric gradient y = grad f(theta_K) for f = expected reward (accuracy) on evaluation prompts (Appendix I):
M responses per prompt sampled from the final policy with vLLM, binary rewards, leave-one-out advantages
A_ij = r_ij - mean_{k != j} r_ik (unbiased; no std division), and y = (1/NM) sum_ij A_ij grad log pi(y_ij | x_i),
computed in fp32 on one GPU. Saved as a torch file {'y', 'metric_val', 'rewards_per_prompt', 'config', ...}."""

import gc
import importlib
import os
import time

import numpy as np
import torch

from .fresh import _setup_worker_env


def load_eval_prompts(data_file, n_prompts=None, offset=0):
    import pandas as pd
    df = pd.read_parquet(data_file)
    if n_prompts is not None:
        df = df.iloc[offset:offset + n_prompts]
    return ([row["prompt"][0]["content"] for _, row in df.iterrows()],
            [row["reward_model"]["ground_truth"] for _, row in df.iterrows()])


def _sample_subset(prompts, offset, adapter, model_id, lora_rank, chat_kwargs, n_samples, temperature,
                   max_new_tokens, seed):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=model_id, tokenizer=model_id, enable_lora=True, max_lora_rank=lora_rank, max_loras=2,
              trust_remote_code=True, attention_backend="FLASH_ATTN", max_model_len=2048, seed=seed)
    tok = llm.get_tokenizer()
    formatted = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                         **chat_kwargs) for p in prompts]
    outs = llm.generate(formatted, SamplingParams(temperature=temperature, max_tokens=max_new_tokens, n=n_samples,
                                                  seed=seed), lora_request=LoRARequest("eval", 1, adapter))
    rollouts = []
    for i, out in enumerate(outs):
        plen = len(tok.encode(formatted[i], add_special_tokens=False))
        for s in out.outputs:
            rollouts.append({"prompt_idx": offset + i, "prompt_text": formatted[i], "response_text": s.text,
                             "prompt_length": plen, "response_length": len(s.token_ids),
                             "response_token_ids": list(s.token_ids)})
    del llm
    gc.collect()
    return rollouts


def _sampling_worker(gpu_id, args, result_q, parent_cvd):
    _setup_worker_env(gpu_id, parent_cvd, args[-1])
    try:
        result_q.put((gpu_id, _sample_subset(*args)))
    except Exception as e:
        import traceback
        traceback.print_exc()
        result_q.put(("error", gpu_id, str(e)))
    finally:
        result_q.put(None)


def sample_rollouts(prompts, adapter, model_id, lora_rank, chat_kwargs, n_samples, temperature, max_new_tokens,
                    seed, n_gpus):
    """n_samples responses per prompt; prompts split into contiguous chunks across GPUs."""
    if n_gpus <= 1:
        return _sample_subset(prompts, 0, adapter, model_id, lora_rank, chat_kwargs, n_samples, temperature,
                              max_new_tokens, seed)
    import torch.multiprocessing as mp
    size = (len(prompts) + n_gpus - 1) // n_gpus
    chunks = [(prompts[i * size:(i + 1) * size], i * size) for i in range(n_gpus)]
    parent = os.environ.get("CUDA_VISIBLE_DEVICES")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = []
    for g, (ch, off) in enumerate(chunks):
        if not ch:
            continue
        p = ctx.Process(target=_sampling_worker, args=(g, (ch, off, adapter, model_id, lora_rank, chat_kwargs,
                                                           n_samples, temperature, max_new_tokens, seed), q, parent))
        p.start()
        procs.append(p)
    out, errors, done = [], [], 0
    while done < len(procs):
        item = q.get()
        if item is None:
            done += 1
        elif item[0] == "error":
            errors.append(item)
        else:
            out.extend(item[1])
    for p in procs:
        p.join(timeout=60)
    if errors:
        raise RuntimeError(f"sampling failed: {errors}")
    out.sort(key=lambda r: r["prompt_idx"])
    return out


def rewards_and_advantages(rollouts, ground_truths, env, reward_kwargs=None):
    """Binary rewards and leave-one-out advantages (single-sample groups get 0)."""
    mod = importlib.import_module("opci.envs.gsm8k" if env == "gsm8k" else f"opci.envs.{env}.reward")
    data_source = {"rlve": "mixed_rlve"}.get(env, env)
    rewards = np.array([mod.compute_score(data_source, r["response_text"], ground_truths[r["prompt_idx"]],
                                          **(reward_kwargs or {}))["score"] for r in rollouts])
    adv = np.zeros_like(rewards, dtype=np.float32)
    idx = np.array([r["prompt_idx"] for r in rollouts])
    for i in np.unique(idx):
        m = idx == i
        n = int(m.sum())
        if n > 1:
            adv[m] = rewards[m] - (rewards[m].sum() - rewards[m]) / (n - 1)
    return rewards, adv


def policy_gradient(rollouts, advantages, config, checkpoint_dir, step, grad_batch_size, device="cuda"):
    """y = sum_ij (A_ij / N) grad log pi(y_ij | x_i) over the LoRA parameters at global_step_<step>."""
    from .. import verl_io
    from . import model as M
    model, tok, named = M.load_policy(config, device)
    ckpts = verl_io.load_lora_checkpoints(checkpoint_dir, model)
    M.set_lora_state(model, ckpts[verl_io.lora_steps(checkpoint_dir).index(step)], device)
    model.eval()
    params = [p for _, p in named]
    cache, seqs, pl, rl = {}, [], [], []
    for r in rollouts:
        if r["prompt_idx"] not in cache:
            cache[r["prompt_idx"]] = tok(r["prompt_text"], return_tensors="pt", add_special_tokens=False).input_ids[0]
        p_ids = cache[r["prompt_idx"]]
        seqs.append(p_ids.tolist() + list(r["response_token_ids"]))
        pl.append(len(p_ids))
        rl.append(len(r["response_token_ids"]))
    N = len(rollouts)
    adv_t = torch.tensor(advantages, dtype=torch.float32, device=device)
    acc = [torch.zeros_like(p) for p in params]
    for i0 in range(0, N, grad_batch_size):
        a = adv_t[i0:i0 + grad_batch_size]
        if a.abs().max() < 1e-30:
            continue
        ids, mask = M.pad_and_batch(seqs[i0:i0 + grad_batch_size], tok.pad_token_id, device)
        lp = torch.stack(M.forward_log_probs(model, ids, mask, pl[i0:i0 + grad_batch_size], rl[i0:i0 + grad_batch_size]))
        gs = torch.autograd.grad((a * lp).sum() / N, params)
        for x, g in zip(acc, gs):
            x.add_(g.detach())
        del lp, gs
        torch.cuda.empty_cache()
    return torch.cat([g.flatten() for g in acc]).detach()


def metric_gradient(root, run, step, data_file, env, out_path, *, n_prompts=1000, offset=0, n_samples=32,
                    temperature=1.0, max_new_tokens=None, seed=42, n_gpus=1, grad_batch_size=2, model_path=None,
                    eval_only=False, log=print):
    from .. import verl_io
    try:
        from verl.workers.engine.utils import enable_full_determinism
        enable_full_determinism(seed)
    except ImportError:
        torch.manual_seed(seed)
    paths = verl_io.run_paths(root, run)
    config = verl_io.load_config(paths["config"], model_path=model_path)
    raw = config["raw"]
    max_new_tokens = max_new_tokens or raw.get("data", {}).get("max_response_length", 1024)
    reward_kwargs = (raw.get("reward", {}).get("custom_reward_function", {}).get("reward_kwargs", {}) or {})
    adapter = os.path.join(paths["checkpoints"], f"global_step_{step}", "actor", "lora_adapter")
    prompts, gts = load_eval_prompts(data_file, n_prompts, offset)
    t0 = time.time()
    rollouts = sample_rollouts(prompts, adapter, config["model_id"], config["lora_r"], config["chat_kwargs"],
                               n_samples, temperature, max_new_tokens, seed, n_gpus)
    rewards, adv = rewards_and_advantages(rollouts, gts, env, reward_kwargs)
    log(f"[metric] {len(rollouts)} rollouts in {time.time() - t0:.0f}s: accuracy {rewards.mean():.4f}")
    y = None if eval_only else policy_gradient(rollouts, adv, config, paths["checkpoints"], step, grad_batch_size)
    per = np.zeros((len(prompts), n_samples), dtype=np.float32)
    cnt = np.zeros(len(prompts), dtype=np.int64)
    for i, r in enumerate(rollouts):
        j = cnt[r["prompt_idx"]]
        if j < n_samples:
            per[r["prompt_idx"], j] = rewards[i]
            cnt[r["prompt_idx"]] += 1
    art = {"metric_val": float(rewards.mean()), "mode": "eval_only" if eval_only else "generation", "run_name": run,
           "checkpoint_step": step, "model_id": config["model_id"], "env": env,
           "rewards_per_prompt": torch.from_numpy(per),
           "config": {"n_prompts": len(prompts), "prompt_offset": offset, "n_samples": n_samples,
                      "temperature": temperature, "max_new_tokens": max_new_tokens, "seed": seed,
                      "grad_batch_size": grad_batch_size, "n_rollouts": len(rollouts),
                      "n_nonzero_advantages": int(np.sum(np.abs(adv) > 1e-30)), "n_gpus_sampling": n_gpus}}
    if y is not None:
        art["y"] = y.cpu()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(art, out_path)
    log(f"[metric] saved {out_path}")
    return art
