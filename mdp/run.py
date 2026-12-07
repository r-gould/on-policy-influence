"""The paper's linear-MDP runs (Section 5.1), CPU only.

  python -m mdp.run validate  --train_seed 1 --n_seeds 128 --out runs/seeds_1_128
      Trains n_seeds runs (seeds train_seed .. train_seed + n_seeds - 1, vectorised), scores every event with OnPol,
      OffPol, Direct, TracIn and IF (metric: log-prob of the optimal actions on held-out states), and for every training
      state retrains each seed with that state's advantages zeroed (paired: same seed and rollout random numbers).
      Writes paired_validation_*.json (per-state influences and ablation effects per seed).
      Figure 3 = 8 such shards (seeds 1-1024), pooled by `python -m mdp.plot_validation`.

  python -m mdp.run intervene --picks <validate json> --method adjoint --alpha 0.5 --train_seed 1 --n_seeds 128 --out ..
  python -m mdp.run intervene --picks <validate json> --method adjoint --bottom_k 16  ...
      Retrains each seed with its own per-state influences: advantages of state i scaled by 1 + alpha I_i / mean_j |I_j|
      (continuous reweighting), or zeroed for the bottom_k most negative states (bottom-K ablation).
      Figure 4 = methods x (30 alphas, 9 values of K) over the 8 shards, plotted by `python -m mdp.plot_interventions`.

Method names: adjoint = OnPol, hessonly = OffPol, direct = Direct, tracin = TracIn, if = influence functions.
Settings (fixed): 320 training states (20 batches of 16 states x 16 rollouts), K = 100 steps, H = 3, 8 actions, 4-d
states, RNN hidden size 256 with 8-d action embeddings, AdamW lr 3e-3 cosine-decayed to 0.1%, gradient clipping at 1.0,
GRPO advantages centred per group. Influences are summed, and ablations and reweighting applied, over all steps.
"""

import argparse
import os
import sys

import torch

from . import linear_mdp as L

PAPER = dict(n_states=320, feature_dim=4, horizon=3, n_actions=8, state_batch=16, rollout_n=16, n_train_steps=100,
             n_batches=20, lr=3e-3, hidden_dim=256, embed_dim=8, grad_clip=1.0, min_lr_ratio=0.001,
             state_seed=0, init_seed=1, env_seed=0, y_seed=42)


def configs(train_seed):
    """EnvConfig and TrainConfig exactly as the original script builds them from the paper's command line."""
    p = PAPER
    env = L.EnvConfig(n_states=p["n_states"], feature_dim=p["feature_dim"], horizon=p["horizon"],
                      n_actions=p["n_actions"], seed=p["env_seed"], sparse_scoring=False, allowed_actions=None,
                      constrained_positions=None, jackpot_value=0.0, n_states_base=None)
    train = L.TrainConfig(state_batch_size=p["state_batch"], rollout_n=p["rollout_n"],
                          n_train_steps=p["n_train_steps"], lr=p["lr"], seed=train_seed, state_seed=p["state_seed"],
                          n_batches=p["n_batches"], grpo_is_loss=True, optimizer="adamw", mu1=0.9, mu2=0.999,
                          weight_decay=0.0, eps=1e-8, no_v_normalization=False, v_init=0.0, v_init_empirical=False,
                          warmup_k=0, warmup_no_m=False, grad_clip=p["grad_clip"], cosine_schedule=True,
                          min_lr_ratio=p["min_lr_ratio"], no_token_norm=False,
                          adv_std_norm=False, warmup_ratio=0.0, lora_rank=0, lora_alpha=16.0,
                          lora_targets="state_proj,W_h,W_i", lora_init_seed=1)
    return env, train


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mdp.run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="influences of every method + paired ablation ground truth (Figure 3)")
    v.add_argument("--train_seed", type=int, default=1)
    v.add_argument("--n_seeds", type=int, default=128)
    v.add_argument("--out", required=True)
    v.add_argument("--methods", default="adjoint,direct,hessonly,if,tracin")
    v.add_argument("--states", default=None, help="comma-separated training states to ablate (default: all 320)")
    v.add_argument("--skip_ablation", action="store_true", help="influences only")
    i = sub.add_parser("intervene", help="influence-based reweighting or bottom-K ablation (Figure 4)")
    i.add_argument("--picks", required=True, help="the validate json of the same seeds")
    i.add_argument("--method", default="adjoint", choices=["adjoint", "direct", "hessonly", "if", "tracin"])
    g = i.add_mutually_exclusive_group(required=True)
    g.add_argument("--alpha", type=float, help="continuous reweighting strength")
    g.add_argument("--bottom_k", type=int, help="ablate the K most negative states")
    i.add_argument("--train_seed", type=int, default=1)
    i.add_argument("--n_seeds", type=int, default=128)
    i.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_default_dtype(torch.float32)
    env, train = configs(a.train_seed)
    p = PAPER
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "validate":
        m = {s.strip() for s in a.methods.split(",") if s.strip()}
        bad = m - {"adjoint", "direct", "hessonly", "if", "tracin"}
        if bad or not m:
            sys.exit(f"--methods: unknown {sorted(bad)}" if bad else "--methods is empty")
        L.paired_validation(env, train, p["hidden_dim"], p["embed_dim"], init_seed=p["init_seed"], n_seeds=a.n_seeds,
                            out_dir=a.out, y_seed=p["y_seed"],
                            validation_states=[int(s) for s in a.states.split(",")] if a.states else None,
                            compute_adjoint="adjoint" in m, compute_direct="direct" in m,
                            compute_hessonly="hessonly" in m, compute_if="if" in m, compute_tracin="tracin" in m,
                            compute_exact_onpol=False, if_solver="cg", if_damping=0.05, cg_iters=200, cg_tol=1e-6,
                            use_vmap=True, seed_vectorize=True, ablation_seed_offset=0, load_influence_from=None, skip_ablation=a.skip_ablation)
    else:
        L.training_curve(env, train, p["hidden_dim"], p["embed_dim"], seed_vectorize=True, init_seed=p["init_seed"],
                         n_seeds=a.n_seeds, out_dir=a.out, ablate_picks_path=None, ablate_state_idxs=None,
                         intervention_alpha=a.alpha,
                         per_seed_ablate_picks_from=a.picks if a.bottom_k is not None else None,
                         per_seed_ablate_bottom_k=a.bottom_k, per_seed_ablate_method=a.method,
                         keep_positive_picks=False,
                         per_seed_intervention_picks_from=a.picks if a.alpha is not None else None,
                         per_seed_intervention_method=a.method, per_seed_intervention_norm="global")


if __name__ == "__main__":
    main()
