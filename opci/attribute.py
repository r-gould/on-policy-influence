"""Influence scores of every training event of a verl GRPO run, for the methods of the paper (Section 3.3):
    onpol     OnPol    (H + Pi)              -> <out>/onpol/      (influence + influence_direct = Direct)
    offpol    OffPol   (Pi = 0)              -> <out>/offpol/
    augonpol  augOnPol (Pi pooled over the realised batch and fresh replicate batches) -> <out>/augonpol/
Direct comes with every method's output (key influence_direct). Methods in one group share a single backward sweep
(each event's forward and first backward is shared between them); groups run one after another. The RLVE runs of
the paper ran three jobs: [onpol], [offpol] and [augonpol, onpol]."""

import json
import os
import time

import torch

from . import sweep as SW
from . import verl_io
from .lm.backend import LMBackend
from .optim import opt_spec_from_config

ONPOL = {"onpol": "realized", "offpol": "none", "augonpol": "pool"}


def load_run(root, run, model_path=None, token_norm=True, log=print):
    paths = verl_io.run_paths(root, run)
    config = verl_io.load_config(paths["config"], model_path=model_path)
    if config["loss_agg_mode"] != "token-mean":
        raise NotImplementedError(f"loss_agg_mode {config['loss_agg_mode']!r}")
    history = verl_io.load_rollouts(paths["rollouts"])
    if token_norm:
        verl_io.apply_token_norm(history, config["raw"], log=log)
    missing = [k for k, h in enumerate(history) if h.get("learning_rate") is None]
    if missing:
        raise ValueError(f"rollouts lack the logged learning_rate at steps {missing[:5]}")
    return paths, config, history


def attribute(root, run, y_path, out_dir, *, groups=(("onpol", "offpol", "augonpol"),), mode="recompute",
              n_gpus=1, devices=None, batch_size=2, hvp_batch_size=1, paug_schedule="13:8,25:4,38:2",
              paug_seed=12345, model_path=None, token_norm=True, env=None, data_files=None, log=print):
    """Write <out_dir>/<method>/attribution_results.json for every method in groups (a method in several groups is
    written by the first). y_path: torch file with the metric gradient under 'y' (lm/metric.py)."""
    t0 = time.time()
    paths, config, history = load_run(root, run, model_path, token_norm, log)
    art = torch.load(y_path, map_location="cpu", weights_only=False)
    y = art["y"].to(torch.float32)
    K = len(history)
    fresh = None
    if any("augonpol" in g for g in groups):
        from .lm import fresh as FR
        sched = {k: J for k, J in FR.parse_schedule(paug_schedule).items() if k < K}
        if sched:
            fresh = FR.fresh_batches(root, run, config, sched, paug_seed, n_gpus,
                                     save_path=os.path.join(out_dir, f"fresh_rollouts_seed{paug_seed}.pt"),
                                     env=env, data_files=data_files, token_norm=token_norm, log=log)
    opt = opt_spec_from_config(config)
    log(f"[opci] {run}: K={K}, {'AdamW' if opt.adam else 'SGD'}, clip {opt.grad_clip}, mode {mode}")
    done = set()
    for group in groups:
        group = list(group)
        if all(m in done for m in group):
            continue
        be = LMBackend(config, paths["checkpoints"], history, fresh=fresh, n_gpus=n_gpus, devices=devices,
                       mode=mode, batch_size=batch_size, hvp_batch_size=hvp_batch_size, n_slots=len(group), log=log)
        try:
            cache = be.build_cache()
            specs = [{"y": y, "onpol": ONPOL[m], "direct": True} for m in group]
            res = SW.adjoint_sweep_multi(be, specs, opt, log=log)
        finally:
            be.close()
        for m, r in zip(group, res):
            if m in done:   # already written by an earlier group (ran here only to share the sweep, as the RLVE jobs did)
                continue
            meta = {"method": m, "mode": mode, "y": os.path.abspath(y_path),
                    "metric_val": float(art.get("metric_val", float("nan"))), "joint_with": group,
                    "clip_ratios": r["clip_ratios"], "grad_norms": r["grad_norms"], "timing": r["timing"],
                    "cache": cache, "token_norm": token_norm,
                    "augonpol": ({"schedule": paug_schedule, "seed": paug_seed} if m == "augonpol" else None)}
            verl_io.save_scores(os.path.join(out_dir, m), r["scores"], history, r["scores_direct"],
                                method_key="influence", meta=meta)
            log(f"[opci] {m}: scores -> {os.path.join(out_dir, m)}")
            done.add(m)
    log(f"[opci] done in {time.time() - t0:.0f}s")


def second_order_run(root, run, y_path, out_path, events, *, n_gpus=1, devices=None, hvp_batch_size=1, n_slots=8,
                     model_path=None, token_norm=True, log=print):
    """Second-order influences of the given events [(k, z)] (OnPol); writes a JSON list."""
    from .second_order import second_order
    paths, config, history = load_run(root, run, model_path, token_norm, log)
    y = torch.load(y_path, map_location="cpu", weights_only=False)["y"].to(torch.float32)
    be = LMBackend(config, paths["checkpoints"], history, n_gpus=n_gpus, devices=devices,
                   hvp_batch_size=hvp_batch_size, n_slots=max(int(n_slots), 2), log=log)
    try:
        res = second_order(be, opt_spec_from_config(config), y, events, log=log)
    finally:
        be.close()
    rows = [{"step": k, "idx": z, **v} for (k, z), v in sorted(res.items())]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=1)
    return rows
