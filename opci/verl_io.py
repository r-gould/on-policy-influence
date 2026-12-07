"""Reading a verl GRPO training run (resolved hydra config, per-step rollout dumps, per-step LoRA adapters) and
writing influence scores.

Expected layout (see README): <root>/hydra/<run>/.hydra/config.yaml, <root>/rollouts/<run>/{1..K}.jsonl (one row per
rollout: prompt_ids, prompt_length, response_ids, response_length, advantages (summed over response tokens), score,
learning_rate), <root>/checkpoints/<run>/global_step_{0..K}/actor/lora_adapter/adapter_model.safetensors.
"""

import json
import os
import re

import numpy as np
import yaml

TOKEN_NORM_TAG = "verl_microbatch"


def run_paths(root, run):
    return {"config": os.path.join(root, "hydra", run, ".hydra", "config.yaml"),
            "rollouts": os.path.join(root, "rollouts", run),
            "checkpoints": os.path.join(root, "checkpoints", run)}


def load_config(config_path, model_path=None):
    """The attribution-relevant settings of a resolved hydra config (verl's defaults where a key is absent).
    model_path overrides actor_rollout_ref.model.path (e.g. a local copy of the base model)."""
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    arr = raw.get("actor_rollout_ref", {})
    model_cfg, actor_cfg = arr.get("model", {}), arr.get("actor", {})
    rollout_cfg, data_cfg = arr.get("rollout", {}), raw.get("data", {})
    optim_cfg = actor_cfg.get("optim", {})
    override = optim_cfg.get("override_optimizer_config", {}) or {}
    name = optim_cfg.get("optimizer", "AdamW").lower()
    betas = tuple(optim_cfg.get("betas", [0.9, 0.999]))
    if "adam" not in name and (float(override.get("momentum", 0)) != 0 or float(override.get("dampening", 0)) != 0):
        raise NotImplementedError("SGD with momentum or dampening is not supported")
    targets = model_cfg.get("target_modules", "all-linear")
    if isinstance(targets, list) and targets == ["all-linear"]:
        targets = "all-linear"
    return {
        "model_id": model_path or model_cfg.get("path", ""),
        "lora_r": int(model_cfg.get("lora_rank", 0) or 0),
        "lora_alpha": model_cfg.get("lora_alpha", 16),
        "lora_target_modules": targets,
        "optimizer": name,
        "adam": "adam" in name,
        "beta1": betas[0],
        "beta2": betas[1],
        "weight_decay": optim_cfg.get("weight_decay", 0.01),
        "eps": float(override.get("eps", 1e-8)),
        "grad_clip": actor_cfg.get("grad_clip", optim_cfg.get("clip_grad", 1.0)),
        "loss_agg_mode": actor_cfg.get("loss_agg_mode", "token-mean"),
        "train_batch_size": int(data_cfg.get("train_batch_size", 32)),
        "max_response_length": int(data_cfg["max_response_length"]),
        "temperature": float(rollout_cfg.get("temperature", 1.0)),
        "rollout_n": int(rollout_cfg.get("n", 1)),
        "chat_kwargs": data_cfg.get("apply_chat_template_kwargs", {}) or {},
        "raw": raw,
    }


def load_rollouts(rollout_dir):
    """Per-step histories (0-based step k = file k+1): token_ids (prompt + response, unpadded), prompt_lengths,
    response_lengths, total_response_tokens, advantages (per token, as the loss uses it), rewards, learning_rate."""
    files = sorted((int(m.group(1)), os.path.join(rollout_dir, f)) for f in os.listdir(rollout_dir)
                   if (m := re.match(r"^(\d+)\.jsonl$", f)))
    if not files:
        raise FileNotFoundError(f"no <step>.jsonl files in {rollout_dir}")
    history = []
    for step, path in files:
        rows = [json.loads(line) for line in open(path) if line.strip()]
        if not rows:
            continue
        tok, pl, rl, adv, rew = [], [], [], [], []
        for r in rows:
            p, n = r["prompt_length"], r["response_length"]
            tok.append((r["prompt_ids"][-p:] if p > 0 else []) + (r["response_ids"][:n] if n > 0 else []))
            pl.append(p)
            rl.append(n)
            a = r.get("advantages", 0.0)   # verl dumps the per-token advantage summed over the response
            adv.append(a / n if n > 0 else 0.0)
            rew.append(r.get("rewards", r.get("score", 0.0)))
        history.append({"step": step - 1, "token_ids": tok, "prompt_lengths": pl, "response_lengths": rl,
                        "total_response_tokens": sum(rl), "advantages": np.array(adv), "rewards": np.array(rew),
                        "learning_rate": rows[0].get("learning_rate")})
    return history


def lora_steps(checkpoint_dir):
    """Sorted global_step numbers with a LoRA adapter."""
    return sorted(int(m.group(1)) for e in os.listdir(checkpoint_dir) if (m := re.match(r"^global_step_(\d+)$", e))
                  and os.path.exists(os.path.join(checkpoint_dir, e, "actor", "lora_adapter",
                                                  "adapter_model.safetensors")))


def load_lora_checkpoints(checkpoint_dir, model):
    """[theta_0, ..., theta_K] as LoRA state dicts keyed by `model`'s (PEFT) parameter names; theta_k =
    global_step_k (before update k)."""
    from safetensors.torch import load_file
    steps = lora_steps(checkpoint_dir)
    if steps != list(range(len(steps))) or not steps:
        raise FileNotFoundError(f"LoRA checkpoints must cover global_step_0..K contiguously in {checkpoint_dir}")
    names = {n for n, _ in model.named_parameters() if "lora_" in n}
    adapter = "default"
    for n in names:
        if (m := re.search(r"\.lora_[AB]\.(\w+)\.weight$", n)):
            adapter = m.group(1)
            break
    key_map = {n.replace(f".lora_A.{adapter}.weight", ".lora_A.weight").replace(
        f".lora_B.{adapter}.weight", ".lora_B.weight"): n for n in names}
    out = []
    for s in steps:
        st = load_file(os.path.join(checkpoint_dir, f"global_step_{s}", "actor", "lora_adapter",
                                    "adapter_model.safetensors"))
        out.append({key_map.get(k, k): v.cpu() for k, v in st.items()})
    return out


# ---------------------------------------------------------------------------------------------------------------
# verl's per-event loss weights
# ---------------------------------------------------------------------------------------------------------------

def token_norm_layout(raw):
    """(data-parallel world size, micro-batch rows per rank), after checking the run trained the way
    token_norm_factors assumes: verl's legacy actor averages the vanilla policy loss over each micro-batch's own
    response tokens, scales each micro-batch by 1 / gradient accumulation and averages the data-parallel ranks."""
    act, tr = raw["actor_rollout_ref"]["actor"], raw["trainer"]
    problems = []
    if act.get("use_dynamic_bsz"):
        problems.append("use_dynamic_bsz")
    if int(act.get("ppo_epochs", 1)) != 1:
        problems.append(f"ppo_epochs={act.get('ppo_epochs')}")
    if int(act["ppo_mini_batch_size"]) != int(raw["data"]["train_batch_size"]):
        problems.append(f"mini-batch {act['ppo_mini_batch_size']} != batch {raw['data']['train_batch_size']}")
    if act.get("loss_agg_mode", "token-mean") != "token-mean":
        problems.append(f"loss_agg_mode={act.get('loss_agg_mode')}")
    if (act.get("policy_loss") or {}).get("loss_mode", "vanilla") != "vanilla":
        problems.append(f"policy loss {(act.get('policy_loss') or {}).get('loss_mode')}")
    if tr.get("balance_batch"):
        problems.append("trainer.balance_batch")
    if act.get("shuffle"):
        problems.append("actor.shuffle")
    if tr.get("use_legacy_worker_impl", "auto") == "disable":
        problems.append("new engine worker")
    if problems:
        raise NotImplementedError(f"cannot reproduce verl's loss weights for this run: {'; '.join(problems)}")
    return int(tr["n_gpus_per_node"]) * int(tr["nnodes"]), int(act["ppo_micro_batch_size_per_gpu"])


def token_norm_factors(resp_lens, world, micro):
    """Per row T / (n_mb * T_mb): verl's weight of a row divided by -A/T (T = the step's response tokens)."""
    L = np.asarray(resp_lens, dtype=np.float64)
    if len(L) % (world * micro):
        raise ValueError(f"{len(L)} rows do not split into {world} ranks x micro-batches of {micro}")
    t_mb = L.reshape(-1, micro).sum(1)
    T = max(L.sum(), 1.0)
    f = np.where(t_mb > 0, T / (len(t_mb) * np.maximum(t_mb, 1.0)), 1.0)
    return f.repeat(micro)


def apply_token_norm(history, raw, log=print):
    """Fold verl's weights into every step's advantages in place (raw advantages kept in 'advantages_raw')."""
    world, micro = token_norm_layout(raw)
    allf = []
    for h in history:
        if h.get("token_norm") is not None:
            raise RuntimeError(f"token weights already applied to step {h.get('step')}")
        f = token_norm_factors(h["response_lengths"], world, micro)
        a = np.asarray(h["advantages"], dtype=np.float64)
        h["advantages_raw"], h["advantages"], h["token_norm_factor"], h["token_norm"] = a.copy(), a * f, f, TOKEN_NORM_TAG
        allf.append(f[a != 0])
    allf = np.concatenate(allf) if allf else np.zeros(0)
    if allf.size:
        log(f"  [verl] token weights ({world} ranks x micro-batches of {micro}): factor median "
            f"{np.median(allf):.3f}, 5-95% {np.percentile(allf, 5):.3f}-{np.percentile(allf, 95):.3f}")


def apply_token_norm_fresh(fresh, raw):
    """The same weights for fresh replicate batches (each laid out as a training batch)."""
    world, micro = token_norm_layout(raw)
    for k, fr in fresh.items():
        if fr.get("token_norm") is not None:
            raise RuntimeError(f"token weights already applied to fresh step {k}")
        J, N = fr["advs"].shape
        rl = np.asarray(fr["history"]["response_lengths"], dtype=np.float64).reshape(J, N)
        f = np.stack([token_norm_factors(rl[j], world, micro) for j in range(J)])
        fr["advs_raw"] = fr["advs"].copy()
        fr["advs"] = (fr["advs"] * f).astype(fr["advs"].dtype)
        fr["token_norm"] = TOKEN_NORM_TAG
    return fresh


# ---------------------------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------------------------

def save_scores(output_dir, scores, history, scores_direct=None, method_key="influence", meta=None):
    """Per-event scores as JSON: attribution_results.json (one entry per event: step, idx, reward, advantage,
    `method_key`, influence_direct) plus meta.json."""
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for k in sorted(scores):
        adv = history[k].get("advantages_raw", history[k]["advantages"])
        fac = history[k].get("token_norm_factor")
        rew = history[k].get("rewards")
        for z, s in enumerate(scores[k]):
            r = {"step": int(k), "idx": int(z), "reward": float(rew[z]) if rew is not None else 0.0,
                 "advantage": float(adv[z]), method_key: float(s)}
            if fac is not None:
                r["verl_weight_factor"] = float(fac[z])
            if scores_direct is not None and k in scores_direct:
                r["influence_direct"] = float(scores_direct[k][z])
            rows.append(r)
    with open(os.path.join(output_dir, "attribution_results.json"), "w") as f:
        json.dump(rows, f)
    if meta is not None:
        tmp = os.path.join(output_dir, f"meta.json.tmp{os.getpid()}")
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(tmp, os.path.join(output_dir, "meta.json"))
