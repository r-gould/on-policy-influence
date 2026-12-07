"""Backward sweep of Algorithm 1 over a recorded training run, for one or several metric gradients y at once.

Methods (the `onpol` mode of a sweep):
    'realized'  OnPol:    J = I - eta (H + Pi), H and Pi estimated on the run's own batch
    'none'      OffPol:   Pi = 0
    'pool'      augOnPol: as OnPol, with Pi averaged over the realised batch and J fresh replicate batches
Direct (H = Pi = 0) comes with every sweep (`direct=True`): it only needs the y-channel of the adjoint.

The model enters through a backend (duck-typed; see lm/backend.py):
    K, d                          steps, number of trained parameters
    lr(k), T(k)                   logged learning rate and token normaliser of step k (0-based)
    advantages(k)                 per-event loss weights' advantages (np.ndarray; verl's token weights folded in)
    batch_grad(k)                 (d,) unclipped batch gradient at theta_k (a new tensor)
    step_pass_multi(k, [(alpha, alpha_dir, onpol, slot), ...], need_Z)
                                  -> per item (dots, dots_dir, Z): g_z . alpha and g_z . alpha_dir for every event
                                     (0 where A_z = 0), Z = (H + Pi) alpha with the item's estimator (None unless need_Z)
    max_sweeps                    number of slots of step_pass_multi
    optional: alpha_buffers(slot) -> (alpha, alpha_dir) buffers the backend reads (the sweep writes there in place)
Scores: score(k, z) = -(cr_k A_z / T_k) g_z . alpha_k, with cr_k the step's (frozen) clip ratio.
The O(d) algebra runs in place into reused buffers, operation for operation as the out-of-place expressions.
"""

import math
import os
import time

import numpy as np
import torch

from .optim import adam_factors, vector_norm

ONPOL_MODES = ("realized", "none", "pool")


def mode_terms(onpol):
    """(has_pi, pool_pi): whether the method has an on-policy term, and whether it is pooled over fresh batches."""
    if onpol not in ONPOL_MODES:
        raise ValueError(f"onpol must be one of {ONPOL_MODES}, got {onpol!r}")
    return onpol != "none", onpol == "pool"


def _times(x, c, out):
    """x * c into out (x a tensor) or as a number (x a scalar factor, e.g. SGD's A = 1)."""
    return torch.mul(x, c, out=out) if torch.is_tensor(x) else x * c


def param_views(flat, params):
    """Views of a flat (d,) vector shaped like each parameter in `params`."""
    out, o = [], 0
    for p in params:
        n = p.numel()
        out.append(flat[o:o + n].view(p.shape))
        o += n
    assert o == flat.numel(), (o, flat.numel())
    return out


def per_event_pass_multi(params, micro_batches, alphas, alpha_dirs, n_out, Zs):
    """Per-event dot products, Hessian term and on-policy term for several sweeps; one forward and one first backward
    per event serve every sweep. micro_batches: (lp_fn, entries); lp_fn() returns a 1-D tensor of log-probs with a graph
    to params; entries (j, out, hs, fs): position j in that tensor, out = index in the dot arrays (realised events) or
    None (fresh events), hs / fs = per sweep the coefficient of grad^2 lp alpha and of (g . alpha) g, added into Zs[i]
    in place. alpha_dirs[i] / Zs[i] may be None. Returns (list of dots, list of dots_dir), float64 arrays of n_out."""
    S = len(alphas)
    dots = [np.zeros(n_out) for _ in range(S)]
    dots_dir = [np.zeros(n_out) if alpha_dirs[i] is not None else None for i in range(S)]
    av = [param_views(alphas[i], params) for i in range(S)]
    adv = [param_views(alpha_dirs[i], params) if alpha_dirs[i] is not None else None for i in range(S)]
    zv = [param_views(Zs[i], params) if Zs[i] is not None else None for i in range(S)]
    for lp_fn, entries in micro_batches:
        entries = [e for e in entries if e[1] is not None or any(x != 0 for x in e[2]) or any(x != 0 for x in e[3])]
        if not entries:
            continue
        lp = lp_fn()
        for j, out, hs, fs in entries:
            g = torch.autograd.grad(lp[j], params, retain_graph=True, create_graph=any(h != 0 for h in hs))
            for i in range(S):
                h, f = hs[i], fs[i]
                if out is None and h == 0 and f == 0:
                    continue
                dot = sum((gp * ap).sum() for gp, ap in zip(g, av[i]))
                if out is not None:
                    dots[i][out] = float(dot)
                    if adv[i] is not None:
                        dots_dir[i][out] = float(sum((gp.detach() * ap).sum() for gp, ap in zip(g, adv[i])))
                if h != 0:
                    hv = torch.autograd.grad(dot, params, retain_graph=True)
                    for zp, hp in zip(zv[i], hv):
                        zp.add_(hp, alpha=h)
                    del hv
                if f != 0:
                    c = f * float(dot)
                    for zp, gp in zip(zv[i], g):
                        zp.add_(gp.detach(), alpha=c)
                del dot
            del g
        del lp
    return dots, dots_dir


class Prepass:
    """Forward pass over the run: clip ratios, batch-gradient norms and the optimiser moments, kept for every step
    (segment >= K) or as (m, v) checkpoints at segment starts, the sweep then recomputing one segment's batch
    gradients at a time (host RAM: 3 x segment x d floats). keep_moments: also keep the raw (m_k, v_k) of every
    step >= k_start (Algorithm 3 needs them; segment >= K only). Independent of y and of the method, so one prepass
    serves every sweep over the same run."""

    def __init__(self, backend, opt, *, k_start=0, segment=None, dtype=torch.float32, spill_dir=None,
                 recompute_rtol=1e-5, keep_moments=False, log=print):
        K, d = backend.K, backend.d
        if not 0 <= k_start < K:
            raise ValueError(f"k_start={k_start} outside [0, {K})")
        segment = K if segment is None else int(segment)
        if segment < 1:
            raise ValueError("segment must be >= 1")
        self.backend, self.opt, self.k_start, self.segment = backend, opt, k_start, segment
        self.K, self.d, self.dtype, self.dev = K, d, dtype, torch.device("cpu")
        self.rtol, self.log = recompute_rtol, log
        self.max_refill_diff = 0.0
        self.clip = opt.grad_clip if opt.grad_clip is not None else math.inf
        self.need_g = opt.adam or math.isfinite(self.clip) or keep_moments
        self.keep_all = segment >= K
        if keep_moments and not self.keep_all:
            raise ValueError("keep_moments needs segment >= K")
        self.cr = [1.0] * K
        self.gnorm = [None] * K
        self.kept, self.moments = {}, {}
        self.spill_dir = spill_dir if (self.need_g and not self.keep_all) else None
        if self.spill_dir:
            os.makedirs(self.spill_dir, exist_ok=True)
        self.ckpt = {}
        self.seg_g, self.seg_mv0, self.seg_lo = {}, None, None
        self.n_refills = 0
        self._work, self._tmp = None, None
        t0 = time.time()
        if self.need_g:
            first_seg = (k_start // segment) * segment
            zero = torch.zeros(d, dtype=dtype)
            m, v = zero.clone(), zero.clone()
            del zero
            for k in range(K):
                if not self.keep_all and k % segment == 0 and k >= first_seg:
                    self._put(k, m, v)
                g = backend.batch_grad(k).to(self.dev, dtype)
                n = vector_norm(g)
                self.gnorm[k] = n
                self.cr[k] = min(1.0, self.clip / max(n, 1e-30))
                gc = self._clipped(g, self.cr[k])
                if opt.adam:
                    self._ema(m, v, gc)
                if self.keep_all and k >= k_start:
                    A, B = self._factors(m, v, k)
                    self.kept[k] = (gc, A, B)
                    if keep_moments:
                        self.moments[k] = (m.clone(), v.clone())
                del g, gc
            del m, v
            self._tmp = None
        self.seconds = time.time() - t0
        log(f"  [sweep] prepass: {K} batch gradients in {self.seconds:.0f}s; "
            + ("all steps kept" if self.keep_all or not self.need_g else f"segment {segment}")
            + (f"; clipped steps {sum(c < 1 for c in self.cr)}" if math.isfinite(self.clip) else ""))

    def _put(self, s, m, v):
        if self.spill_dir:
            path = os.path.join(self.spill_dir, f"mv_{s}.pt")
            tmp = f"{path}.tmp{os.getpid()}"
            torch.save({"m": m.cpu(), "v": v.cpu()}, tmp)
            os.replace(tmp, path)
            self.ckpt[s] = path
        else:
            self.ckpt[s] = (m.clone(), v.clone())

    def _get(self, s):
        c = self.ckpt[s]
        if isinstance(c, str):
            d = torch.load(c, map_location="cpu")
            return d["m"], d["v"]
        return c[0].clone(), c[1].clone()

    @staticmethod
    def _clipped(g, cr):
        return g if cr == 1.0 else g.mul_(cr)   # x * 1.0 == x exactly; g is ours (batch_grad returns a new tensor)

    def _scratch(self):
        if self._tmp is None:
            self._tmp = [torch.empty(self.d, dtype=self.dtype, device=self.dev) for _ in range(2)]
        return self._tmp

    def _ema(self, m, v, gc):
        """m <- mu1 m + (1-mu1) gc, v <- mu2 v + (1-mu2) gc gc, in place."""
        o, t = self.opt, self._scratch()[0]
        m.mul_(o.mu1).add_(torch.mul(gc, 1 - o.mu1, out=t))
        torch.mul(gc, 1 - o.mu2, out=t).mul_(gc)
        v.mul_(o.mu2).add_(t)

    def _factors(self, m, v, k, out=None):
        if not self.opt.adam:
            return 1.0, 0.0
        if out is None:
            return adam_factors(m, v, k, self.opt)
        return adam_factors(m, v, k, self.opt, out=(*out, *self._scratch()))

    def step_factors(self, k):
        """(clipped batch gradient or None, A_k, B_k) at step k >= k_start."""
        if k < self.k_start:
            raise ValueError(f"step {k} below the prepass k_start {self.k_start}")
        if not self.need_g:
            return None, 1.0, 0.0
        if self.keep_all:
            return self.kept[k]
        s = (k // self.segment) * self.segment
        if self.seg_lo != s:
            self.seg_g, self.seg_mv0 = {}, None
            self.seg_mv0 = self._get(s)
            worst = 0.0
            for j in range(s, min(s + self.segment, self.K)):
                g = self.backend.batch_grad(j).to(self.dev, self.dtype)
                n = vector_norm(g)
                worst = max(worst, abs(n - self.gnorm[j]) / max(self.gnorm[j], 1e-30))
                self.seg_g[j] = self._clipped(g, self.cr[j])
                del g
            self.max_refill_diff = max(self.max_refill_diff, worst)
            if worst > self.rtol:
                raise RuntimeError(f"segment {s}: recomputed batch-gradient norm differs from the prepass by "
                                   f"{worst:.2e} (> {self.rtol:.0e}); the backend is not deterministic")
            self.seg_lo = s
            self.n_refills += 1
        gc = self.seg_g[k]
        if not self.opt.adam:
            return gc, 1.0, 0.0
        if self._work is None:
            self._work = [torch.empty(self.d, dtype=self.dtype, device=self.dev) for _ in range(4)]
        m, v, A, B = self._work
        m.copy_(self.seg_mv0[0])
        v.copy_(self.seg_mv0[1])
        for j in range(s, k + 1):
            self._ema(m, v, self.seg_g[j])
        self._factors(m, v, k, out=(A, B))
        return gc, A, B

    def close(self):
        for c in self.ckpt.values():
            if isinstance(c, str) and os.path.exists(c):
                os.remove(c)
        self.ckpt, self.seg_g, self.seg_mv0, self.seg_lo, self.kept = {}, {}, None, None, {}
        self._work, self._tmp = None, None


def adjoint_sweep_multi(backend, specs, opt, *, k_start=0, prepass=None, record=None, log=print):
    """Several sweeps over one run in a single backward pass. specs: dicts with y (d,), onpol, direct. Each step's batch
    gradient and Adam factors are taken once for all sweeps, and the backend shares each event's forward and first
    backward between them. record(k, i, alpha_k, z_k): optional per step and sweep, with alpha_k the adjoint c of
    Algorithm 1 and z_k its z (Algorithm 3 needs both; alpha_k is only valid during the call). k_start: stop the sweep
    at that step (second_order.py starts its window at the earliest sampled event; attribution scores every step).
    Returns one dict per spec: scores {k: (N_k,)}, scores_direct {k: (N_k,)} or None, clip_ratios, grad_norms, timing."""
    for sp in specs:
        mode_terms(sp["onpol"])
    if len(specs) > backend.max_sweeps:
        raise ValueError(f"{len(specs)} sweeps but the backend has {backend.max_sweeps} slots")
    K, d = backend.K, backend.d
    t0 = time.time()
    own = prepass is None
    if own:
        prepass = Prepass(backend, opt, k_start=k_start, dtype=getattr(backend, "dtype", torch.float32), log=log)
    elif prepass.k_start > k_start or prepass.backend is not backend:
        raise ValueError("shared prepass: built for another backend or a larger k_start")
    dev, dtype = prepass.dev, prepass.dtype
    lrs = [float(backend.lr(k)) for k in range(K)]
    wd = opt.weight_decay
    cr = prepass.cr
    sweeps = []
    for i, sp in enumerate(specs):
        zero = torch.zeros(d, dtype=dtype, device=dev)
        sw = {"onpol": sp["onpol"], "direct": bool(sp.get("direct", True)), "y": sp["y"].to(dev, dtype),
              "U": zero.clone(), "V": zero.clone(), "W_t": zero.clone(), "P": zero.clone(), "Q": zero, "decay": 1.0,
              "Z_next": None, "scores": {}, "t_steps": 0.0, "slot": i}
        sw["scores_dir"] = {} if sw["direct"] else None
        del zero
        if hasattr(backend, "alpha_buffers") and dtype == torch.float32:
            sw["alpha_buf"], sw["dir_buf"] = backend.alpha_buffers(i)
            if not sw["direct"]:
                sw["dir_buf"] = None
        else:
            sw["alpha_buf"] = torch.empty(d, dtype=dtype, device=dev)
            sw["dir_buf"] = torch.empty(d, dtype=dtype, device=dev) if sw["direct"] else None
        sweeps.append(sw)
    Wb, tb, Sb = (torch.empty(d, dtype=dtype, device=dev) for _ in range(3))   # per-step scratch, shared
    t_alg = 0.0
    try:
        for k in range(K - 1, k_start - 1, -1):
            gc, A, B = prepass.step_factors(k)
            t1 = time.time()
            for sw in sweeps:
                # in place, operation for operation as: W_t = Z_next + f W_t; W = lr W_t; P = mu1 P + c A;
                # Q = mu2 Q + c B; U = mu1 U + A W; V = mu2 V + B W; S = P - g Q; alpha = -S y - U + g V
                if k < K - 1:
                    f = 1 - lrs[k + 1] * wd
                    sw["decay"] = f * sw["decay"]
                    sw["W_t"].mul_(f).add_(sw["Z_next"])          # (addition commutes)
                c_k = lrs[k] * sw["decay"]
                W = torch.mul(sw["W_t"], lrs[k], out=Wb)
                sw["P"].mul_(opt.mu1).add_(_times(A, c_k, tb))
                sw["Q"].mul_(opt.mu2).add_(_times(B, c_k, tb))
                sw["U"].mul_(opt.mu1).add_(_times(A, W, tb))
                sw["V"].mul_(opt.mu2).add_(_times(B, W, tb))
                S = sw["P"] if gc is None else torch.sub(sw["P"], torch.mul(gc, sw["Q"], out=Sb), out=Sb)
                al, ad = sw["alpha_buf"], sw["dir_buf"]
                if ad is not None:
                    torch.neg(S, out=ad).mul_(sw["y"])            # -S y
                    torch.sub(ad, sw["U"], out=al)
                else:
                    torch.neg(S, out=al).mul_(sw["y"]).sub_(sw["U"])
                if gc is not None:
                    al.add_(torch.mul(gc, sw["V"], out=tb))
                if record is not None:
                    record(k, sw["slot"], al, lrs[k] * (sw["W_t"] + sw["decay"] * sw["y"]))
            need_Z = k > k_start
            t2 = time.time()
            t_alg += t2 - t1
            res = backend.step_pass_multi(
                k, [(sw["alpha_buf"], sw["dir_buf"], sw["onpol"], sw["slot"]) for sw in sweeps], need_Z)
            t3 = time.time()
            adv = np.asarray(backend.advantages(k), dtype=np.float64)
            pref = -(cr[k] * adv / float(backend.T(k)))
            for sw, (dots, dots_dir, Z) in zip(sweeps, res):
                sw["t_steps"] += t3 - t2
                sw["scores"][k] = pref * dots
                if sw["direct"]:
                    sw["scores_dir"][k] = pref * dots_dir
                if need_Z:
                    Zd = Z.to(dev, dtype)                           # Z is ours (a new tensor per step)
                    sw["Z_next"] = Zd if cr[k] == 1.0 else Zd.mul_(cr[k])
            del res
            t_alg += time.time() - t3
    finally:
        if own:
            prepass.close()
    total = time.time() - t0
    out = []
    for sw in sweeps:
        log(f"  [sweep] {sw['onpol']} k={K - 1}..{k_start}: per-step passes {sw['t_steps']:.0f}s, "
            f"sweep algebra {t_alg:.0f}s, total {total:.0f}s" + (f" (joint with {len(sweeps) - 1} more)"
                                                                if len(sweeps) > 1 else ""))
        out.append({"scores": sw["scores"], "scores_direct": sw["scores_dir"], "clip_ratios": list(cr),
                    "grad_norms": list(prepass.gnorm),
                    "timing": {"step_passes_s": sw["t_steps"], "sweep_algebra_s": t_alg, "total_s": total,
                               "joint_sweeps": len(sweeps)}})
    return out
