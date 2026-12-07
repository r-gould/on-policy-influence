"""Merge N paired_validation JSON shards (each with the same n_states but
different train_seed ranges) into a single JSON with concatenated per-seed
arrays.

Assumes shards are identical in:
  - validation_states (state_idx list)
  - state_seed, init_seed, y_seed, hidden_dim, lr, K, optimizer, etc.
  - methods present in predicted_per_seed

Differs only in train_seed (which shifts seed_list by a fixed offset). The
merged output concatenates per-state delta_f_per_seed and predicted_per_seed
arrays in shard-order, so the merged seed axis covers all train_seed ranges.

Usage:
  python -m mdp.merge_shards <out_path> shard1.json shard2.json ... shard8.json
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_path", type=Path)
    ap.add_argument("shards", type=Path, nargs="+",
                    help="2+ paired_validation JSON shard files to merge")
    args = ap.parse_args()
    if len(args.shards) < 2:
        sys.exit("need at least 2 shards to merge")

    shards = []
    for p in args.shards:
        with p.open() as f:
            shards.append(json.load(f))
        print(f"  loaded {p.name}: "
              f"n_seeds={shards[-1]['config']['n_seeds']}, "
              f"base_seed={shards[-1]['config']['base_seed']}, "
              f"n_states={len(shards[-1]['items'])}")

    # Sanity: shards must agree on state list and shared config.
    s0 = shards[0]
    s0_states = [it["state_idx"] for it in s0["items"]]
    s0_methods = set(s0["items"][0]["predicted_per_seed"].keys())
    for sh in shards[1:]:
        sh_states = [it["state_idx"] for it in sh["items"]]
        if sh_states != s0_states:
            sys.exit(f"state_idx lists differ between shards")
        if set(sh["items"][0]["predicted_per_seed"].keys()) != s0_methods:
            sys.exit(f"methods differ between shards")
        for k in ("K", "H", "A", "lr", "rollout_n", "n_batches", "optimizer",
                  "init_seed", "state_seed", "y_seed"):
            if sh["config"].get(k) != s0["config"].get(k):
                sys.exit(f"config field {k!r} differs: "
                         f"{sh['config'].get(k)!r} vs {s0['config'].get(k)!r}")

    # Detect overlapping or duplicate seed ranges (we shouldn't merge the same
    # seed twice, since the rollouts would be identical).
    seed_ranges = []
    for sh in shards:
        bs = sh["config"]["base_seed"]
        ns = sh["config"]["n_seeds"]
        seed_ranges.append((bs, bs + ns - 1))
    print(f"\nseed ranges: {seed_ranges}")
    flat = []
    for lo, hi in seed_ranges:
        flat.extend(range(lo, hi + 1))
    if len(flat) != len(set(flat)):
        sys.exit(f"shard seed ranges overlap → would double-count seeds")

    # Concatenate per-state arrays in shard order.
    merged_items = []
    for i, sid in enumerate(s0_states):
        delta_f = []
        pred = {m: [] for m in s0_methods}
        for sh in shards:
            it = sh["items"][i]
            assert it["state_idx"] == sid, "item order mismatch within shard"
            delta_f.extend(it["delta_f_per_seed"])
            for m in s0_methods:
                pred[m].extend(it["predicted_per_seed"][m])
        merged_items.append({
            "state_idx": int(sid),
            "delta_f_per_seed": delta_f,
            "predicted_per_seed": pred,
        })

    total_seeds = sum(sh["config"]["n_seeds"] for sh in shards)
    merged_config = dict(s0["config"])
    merged_config["n_seeds"] = total_seeds
    # base_seed is no longer a single number — record all shards' base seeds.
    merged_config["base_seed"] = [sh["config"]["base_seed"] for sh in shards]
    merged_config["shard_seed_ranges"] = seed_ranges
    merged_config["merged_from"] = [str(p) for p in args.shards]

    out = {"config": merged_config, "items": merged_items}
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    with args.out_path.open("w") as f:
        json.dump(out, f)
    print(f"\nwrote {args.out_path}  ({total_seeds} seeds × {len(merged_items)} states)")


if __name__ == "__main__":
    main()
