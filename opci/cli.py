"""Command line:
  opci metric-grad   --root R --run RUN --step K --data test.parquet --env {gsm8k,rlve} --out y.pt
  opci attribute     --root R --run RUN --y y.pt --out DIR [--methods onpol,offpol,augonpol] [--mode recompute|cached]
  opci second-order  --root R --run RUN --y y.pt --out so.json --events "5:3,25:17,..." | --sample 5:5,25,50
"""

import argparse


def _groups(s):
    """'onpol,offpol;augonpol,onpol' -> (('onpol', 'offpol'), ('augonpol', 'onpol'))"""
    return tuple(tuple(m.strip() for m in g.split(",") if m.strip()) for g in s.split(";") if g.strip())


def _sample_events(root, run, spec, seed):
    """'5:5,25,50' -> 5 events with non-zero advantage at each of steps 5, 25, 50 (uniform, seeded)."""
    import numpy as np
    from .attribute import load_run
    n_s, steps = spec.split(":", 1)
    _, _, history = load_run(root, run, log=lambda *a: None)
    rng = np.random.default_rng(seed)
    out = []
    for k in (int(x) for x in steps.split(",")):
        nz = np.flatnonzero(np.asarray(history[k]["advantages"]) != 0)
        out += [(k, int(z)) for z in rng.choice(nz, size=min(int(n_s), len(nz)), replace=False)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opci")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", required=True, help="directory holding hydra/, rollouts/, checkpoints/ of the run")
    common.add_argument("--run", required=True, help="run name (subdirectory under each)")
    common.add_argument("--model_path", default=None, help="override the config's base-model path")
    common.add_argument("--n_gpus", type=int, default=1)

    m = sub.add_parser("metric-grad", parents=[common], help="y = grad of expected reward on evaluation prompts")
    m.add_argument("--step", type=int, required=True, help="checkpoint (global_step) to evaluate, usually K")
    m.add_argument("--data", required=True, help="evaluation parquet (prompt, reward_model.ground_truth)")
    m.add_argument("--env", required=True, choices=["gsm8k", "rlve"])
    m.add_argument("--out", required=True)
    m.add_argument("--n_prompts", type=int, default=1000)
    m.add_argument("--n_samples", type=int, default=32)
    m.add_argument("--seed", type=int, default=42)
    m.add_argument("--grad_batch_size", type=int, default=2)

    a = sub.add_parser("attribute", parents=[common], help="per-event influences of the methods")
    a.add_argument("--y", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--methods", default="onpol,offpol,augonpol",
                   help="methods sharing one sweep; ';' separates sweeps run one after another")
    a.add_argument("--mode", default="recompute", choices=["recompute", "cached"])
    a.add_argument("--batch_size", type=int, default=2)
    a.add_argument("--hvp_batch_size", type=int, default=1)
    a.add_argument("--paug_schedule", default="13:8,25:4,38:2")
    a.add_argument("--paug_seed", type=int, default=12345)
    a.add_argument("--env", default=None, choices=["gsm8k", "rlve"], help="reward module (to generate fresh rollouts)")
    a.add_argument("--data_files", default=None, help="local copy of data.train_files (to generate fresh rollouts)")

    s = sub.add_parser("second-order", parents=[common], help="second-order influences of sampled events (OnPol)")
    s.add_argument("--y", required=True)
    s.add_argument("--out", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--events", help="'k:z,k:z,...'")
    g.add_argument("--sample", help="'n:k1,k2,...' = n random events with non-zero advantage at each step")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--hvp_batch_size", type=int, default=1)
    s.add_argument("--slots", type=int, default=8)

    args = ap.parse_args(argv)
    if args.cmd == "metric-grad":
        from .lm.metric import metric_gradient
        metric_gradient(args.root, args.run, args.step, args.data, args.env, args.out, n_prompts=args.n_prompts,
                        n_samples=args.n_samples, seed=args.seed, n_gpus=args.n_gpus,
                        grad_batch_size=args.grad_batch_size, model_path=args.model_path)
    elif args.cmd == "attribute":
        from .attribute import attribute
        attribute(args.root, args.run, args.y, args.out, groups=_groups(args.methods), mode=args.mode,
                  n_gpus=args.n_gpus, batch_size=args.batch_size,
                  hvp_batch_size=args.hvp_batch_size, paug_schedule=args.paug_schedule, paug_seed=args.paug_seed,
                  model_path=args.model_path, env=args.env, data_files=args.data_files)
    else:
        from .attribute import second_order_run
        events = ([tuple(int(x) for x in e.split(":")) for e in args.events.split(",")] if args.events
                  else _sample_events(args.root, args.run, args.sample, args.seed))
        second_order_run(args.root, args.run, args.y, args.out, events, n_gpus=args.n_gpus,
                         hvp_batch_size=args.hvp_batch_size, n_slots=args.slots, model_path=args.model_path)


if __name__ == "__main__":
    main()
