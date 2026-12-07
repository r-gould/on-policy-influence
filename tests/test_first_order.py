"""First-order influences of every method vs exact autograd through the training replay (tiny verl-format run, float64,
in-process CPU workers). Cache-free mode must agree to ~1e-9; cached mode (fp16 gradient cache) to its quantisation."""

import copy
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(__file__))
from tiny_run import G, K, P, TinyRun  # noqa: E402

from opci import sweep as SW  # noqa: E402
from opci import verl_io  # noqa: E402
from opci.lm.backend import LMBackend  # noqa: E402
from opci.optim import opt_spec_from_config  # noqa: E402

METHODS = {"onpol": "realized", "offpol": "none", "augonpol": "pool"}


def engine(tr, mode, n_workers, y):
    paths = verl_io.run_paths(tr.root, tr.run)
    config = verl_io.load_config(paths["config"])
    history = verl_io.load_rollouts(paths["rollouts"])
    verl_io.apply_token_norm(history, config["raw"])
    fresh = verl_io.apply_token_norm_fresh(copy.deepcopy(tr.fresh), config["raw"])
    specs = [{"y": y, "onpol": m, "direct": True} for m in METHODS.values()]
    be = LMBackend(config, paths["checkpoints"], history, fresh=fresh, devices=["cpu"] * n_workers, mode=mode,
                   batch_size=2, hvp_batch_size=1, n_slots=len(specs), dtype=torch.float64, log=lambda *a: None)
    be.build_cache()
    res = SW.adjoint_sweep_multi(be, specs, opt_spec_from_config(config), log=lambda *a: None)
    out = {name: r["scores"] for name, r in zip(METHODS, res)}
    out["direct"] = res[0]["scores_direct"]
    return out


def rel_err(scores, exact):
    m = max(abs(v) for v in exact.values())
    return max(abs(scores[k][z] - exact[(k, z)]) for k in range(K) for z in range(P * G)) / m


CASES = [("adamw", None), ("sgd", None), ("adamw", 0.05), ("sgd", 0.05)]


def test_first_order(opt="adamw", clip=None):
    with tempfile.TemporaryDirectory() as root:
        tr = TinyRun(root, opt=opt, clip=clip).build()
        if clip is not None:
            assert min(tr.cr) < 1.0, "clipping must engage in this case"
        y = torch.randn(sum(p.numel() for _, p in tr.named), dtype=torch.float64,
                        generator=torch.Generator().manual_seed(7))
        exact = {m: tr.exact(m, y) for m in ("onpol", "offpol", "augonpol", "direct")}
        for mode, n_workers, tol in (("recompute", 1, 1e-9), ("recompute", 2, 1e-9), ("cached", 2, 2e-2)):
            got = engine(tr, mode, n_workers, y)
            for m in exact:
                err = rel_err(got[m], exact[m])
                print(f"{opt} clip={clip} {mode} x{n_workers} {m}: rel err {err:.1e}")
                assert err < tol, (opt, clip, mode, n_workers, m, err)
        # the methods must differ from each other here (otherwise the test proves little)
        assert rel_err({k: [exact['offpol'][(k, z)] for z in range(P * G)] for k in range(K)}, exact["onpol"]) > 1e-3


if __name__ == "__main__":
    cases = [c for c in CASES if not sys.argv[1:] or f"{c[0]}:{c[1]}" in sys.argv[1:]]
    for opt, clip in cases:
        test_first_order(opt, clip)
    print("ALL PASS")
