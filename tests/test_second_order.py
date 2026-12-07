"""Second-order influences (Algorithm 3, and Algorithm 2 as its SGD case) vs exact autograd through the training replay:
I_2 = -1/2 d^2 (y . theta_K) / d alpha_e^2 for every event with non-zero advantage (tiny verl-format run, float64,
in-process CPU workers, the LM backend's curvature and (H + Pi) passes)."""

import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(__file__))
from tiny_run import TinyRun  # noqa: E402

from opci import verl_io  # noqa: E402
from opci.lm.backend import LMBackend  # noqa: E402
from opci.optim import opt_spec_from_config  # noqa: E402
from opci.second_order import second_order  # noqa: E402

CASES = [("adamw", None), ("sgd", None), ("adamw", 0.05), ("sgd", 0.05)]


def test_second_order(opt="adamw", clip=None, n_workers=2):
    with tempfile.TemporaryDirectory() as root:
        tr = TinyRun(root, opt=opt, clip=clip).build()
        y = torch.randn(sum(p.numel() for _, p in tr.named), dtype=torch.float64,
                        generator=torch.Generator().manual_seed(7))
        I1, I2 = tr.exact("onpol", y, second_order=True)
        paths = verl_io.run_paths(tr.root, tr.run)
        config = verl_io.load_config(paths["config"])
        history = verl_io.load_rollouts(paths["rollouts"])
        verl_io.apply_token_norm(history, config["raw"])
        be = LMBackend(config, paths["checkpoints"], history, devices=["cpu"] * n_workers, batch_size=2,
                       hvp_batch_size=2, n_slots=3, dtype=torch.float64, log=lambda *a: None)
        events = sorted(I2)
        got = second_order(be, opt_spec_from_config(config), y, events, log=lambda *a: None)
        m1 = max(abs(I1[e]) for e in events)
        m2 = max(abs(I2[e]) for e in events)
        e1 = max(abs(got[e]["I1"] - I1[e]) for e in events) / m1
        e2 = max(abs(got[e]["I2"] - I2[e]) for e in events) / m2
        ratio = max(abs(I2[e]) / max(abs(I1[e]), 1e-30) for e in events)
        print(f"{opt} clip={clip}: {len(events)} events, I1 rel err {e1:.1e}, I2 rel err {e2:.1e} "
              f"(max |I2/I1| {ratio:.2f})")
        assert e1 < 1e-9 and e2 < 1e-8, (opt, clip, e1, e2)
        assert ratio > 1e-3, "second-order terms must be non-negligible here"


if __name__ == "__main__":
    cases = [c for c in CASES if not sys.argv[1:] or f"{c[0]}:{c[1]}" in sys.argv[1:]]
    for opt, clip in cases:
        test_second_order(opt, clip)
    print("ALL PASS")
