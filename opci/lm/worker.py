"""One attribution worker (one device): holds the policy, loads theta_k per request and computes its share of a step:
batch gradient, per-event pass (dots, Hessian term, on-policy term), per-event gradient, or second-order curvature.

Events are split round-robin (realised event z on worker z % n_workers; fresh event e of a step on e % n_workers), and
only events with non-zero advantage do any work. Two modes:
  recompute  every per-event gradient comes from autodiff when needed (nothing stored per event)
  cached     per-event gradients are computed once for every step (build_cache) and kept in host RAM as an fp16 unit
             vector times an fp32 norm; dots, on-policy terms and batch gradients read the cache, Hessian-vector
             products are computed live
"""

import time

import numpy as np
import torch

from .. import sweep as SW
from .. import verl_io
from . import model as M


class StepWorker:
    def __init__(self, config, checkpoint_dir, history, fresh, gid, n_workers, device, *, mode="recompute",
                 batch_size=2, hvp_batch_size=1, dtype=torch.float32, checkpoints=None):
        if mode not in ("recompute", "cached"):
            raise ValueError(f"mode must be 'recompute' or 'cached', got {mode!r}")
        self.gid, self.n, self.device, self.mode, self.dtype = gid, n_workers, device, mode, dtype
        self.history, self.fresh = history, fresh or {}
        self.bs, self.hbs = int(batch_size), int(hvp_batch_size)
        self.model, tok, named = M.load_policy(config, device, dtype)
        self.pad_id = tok.pad_token_id
        self.params = [p for _, p in named]
        self.d = sum(p.numel() for p in self.params)
        self.ckpts = checkpoints if checkpoints is not None else verl_io.load_lora_checkpoints(checkpoint_dir, self.model)
        self.cache = {}

    # -- helpers ----------------------------------------------------------------------------------------------
    def _apply(self, k):
        M.set_lora_state(self.model, self.ckpts[k], self.device)
        self.model.eval()

    def _step(self, k):
        h = self.history[k]
        T = float(max(h["total_response_tokens"], 1))
        A = np.asarray(h["advantages"], dtype=np.float64)
        mine = [z for z in range(len(A)) if z % self.n == self.gid and A[z] != 0.0]
        return h, T, A, mine

    def _fresh_mine(self, k):
        fr = self.fresh.get(k)
        if fr is None:
            return None, []
        J, n = fr["advs"].shape
        out = []
        for j in range(J):
            for i in range(n):
                e = j * n + i
                a = float(fr["advs"][j][i])
                if e % self.n == self.gid and a != 0.0:
                    out.append((e, j, a))
        return fr, out

    def _mb(self, src, entries, size):
        return M.micro_batches(self.model, self.pad_id, src, entries, size, self.device)

    def _sync(self):
        if torch.device(self.device).type == "cuda":
            torch.cuda.synchronize(self.device)

    # -- cached mode -------------------------------------------------------------------------------------------
    def _cache_events(self, src, events):
        """{event: (fp16 unit vector on CPU, fp32 norm)} for events (index list) of one step's batch."""
        out = {}
        for fn, ents in self._mb(src, [(z, z, 0.0, 0.0) for z in events], self.bs):
            lp = fn()
            for j, z, _, _ in ents:
                g = torch.autograd.grad(lp[j], self.params, retain_graph=True)
                flat = torch.cat([gp.reshape(-1) for gp in g])
                nrm = flat.norm().clamp(min=1e-30)
                out[z] = ((flat / nrm).to(torch.float16).cpu(), float(nrm))
                del g, flat
            del lp
        return out

    def build_cache(self):
        """Phase 1 of the cached mode: every realised (and scheduled fresh) event's gradient, for every step."""
        t0 = time.time()
        for k in range(len(self.history)):
            h, _, _, mine = self._step(k)
            self._apply(k)
            entry = {"real": self._cache_events(h, mine)}
            fr, fm = self._fresh_mine(k)
            if fr is not None:
                entry["fresh"] = self._cache_events(fr["history"], [e for e, _, _ in fm])
            self.cache[k] = entry
        self._sync()
        n_ev = sum(len(v["real"]) + len(v.get("fresh", {})) for v in self.cache.values())
        return {"seconds": time.time() - t0, "events": n_ev, "bytes": n_ev * (2 * self.d + 4)}

    def _u(self, entry):
        u16, nrm = entry
        return u16.to(self.device).to(self.dtype), nrm

    # -- tasks ---------------------------------------------------------------------------------------------------
    def batch_grad(self, k):
        """This worker's share of the unclipped batch gradient at theta_k: sum_z (-A_z / T) grad lp_z."""
        h, T, A, mine = self._step(k)
        acc = torch.zeros(self.d, dtype=self.dtype, device=self.device)
        if self.mode == "cached":
            neg16 = torch.tensor(-A, dtype=torch.float16)
            for z in mine:
                u16, nrm = self.cache[k]["real"][z]
                acc.add_((neg16[z].to(self.device) * u16.to(self.device)).to(self.dtype) * nrm)
            acc.div_(T)
            return acc
        self._apply(k)
        for fn, ents in self._mb(h, [(z, None, 0.0, -A[z] / T) for z in mine], self.bs):
            lp = fn()
            loss = sum(f * lp[j] for j, _, _, f in ents)
            gs = torch.autograd.grad(loss, self.params)
            acc.add_(torch.cat([g.reshape(-1) for g in gs]))
            del lp, loss, gs
        return acc

    def step_pass(self, k, alphas, alpha_dirs, onpols, need_Z):
        """Per sweep i: dots g_z . alphas[i] and g_z . alpha_dirs[i] for this worker's events, and its share of
        Z_i = (H + Pi_i) alphas[i] with method onpols[i] (None unless need_Z). Returns (idx, dots, dots_dir, Zs)."""
        h, T, A, mine = self._step(k)
        S = len(alphas)
        terms = [SW.mode_terms(o) for o in onpols]
        pooled = [t[1] for t in terms]
        fr = self.fresh.get(k) if (need_Z and self.fresh and any(pooled)) else None
        Rs = [1 + (fr["advs"].shape[0] if (fr is not None and p) else 0) for p in pooled]
        Zs = [torch.zeros(self.d, dtype=self.dtype, device=self.device) if need_Z else None for _ in range(S)]
        fm = self._fresh_mine(k)[1] if fr is not None else []
        if need_Z:
            ents = [(z, z, tuple(-A[z] / T for _ in range(S)),
                     tuple((-A[z] / ((R if t[1] else 1) * T)) if t[0] else 0.0 for t, R in zip(terms, Rs)))
                    for z in mine]
        else:
            ents = [(z, z, (0.0,) * S, (0.0,) * S) for z in mine]
        fents = []
        for e, j, a in fm:
            Tj = float(max(fr["T"][j], 1.0))
            fents.append((e, None, (0.0,) * S, tuple((-a / (R * Tj)) if t[1] else 0.0 for t, R in zip(terms, Rs))))
        if self.mode == "cached":
            dots, dots_dir = self._cached_pass(k, h, ents, fr, fents, alphas, alpha_dirs, len(A), Zs, need_Z)
        else:
            self._apply(k)
            mbs = self._mb(h, ents, self.hbs if need_Z else self.bs)
            if fents:
                mbs += self._mb(fr["history"], fents, self.bs)
            dots, dots_dir = SW.per_event_pass_multi(self.params, mbs, alphas, alpha_dirs, len(A), Zs)
        idx = np.array(mine, dtype=np.int64)
        return idx, [x[idx] for x in dots], [x[idx] if x is not None else None for x in dots_dir], Zs

    def _cached_pass(self, k, h, ents, fr, fents, alphas, alpha_dirs, n_out, Zs, need_Z):
        S = len(alphas)
        dots = [np.zeros(n_out) for _ in range(S)]
        dots_dir = [np.zeros(n_out) if alpha_dirs[i] is not None else None for i in range(S)]
        av = [SW.param_views(a, self.params) for a in alphas]
        zv = [SW.param_views(Z, self.params) if Z is not None else None for Z in Zs]
        if need_Z:
            self._apply(k)
            for fn, mb in self._mb(h, ents, self.hbs):
                lp = fn()
                for j, z, hs, fs in mb:
                    g = torch.autograd.grad(lp[j], self.params, retain_graph=True, create_graph=True)
                    u, nrm = self._u(self.cache[k]["real"][z])
                    for i in range(S):
                        ua = float(u @ alphas[i])
                        dots[i][z] = ua * nrm
                        if alpha_dirs[i] is not None:
                            dots_dir[i][z] = float(u @ alpha_dirs[i]) * nrm
                        dot = sum((gp * ap).sum() for gp, ap in zip(g, av[i]))
                        hv = torch.autograd.grad(dot, self.params, retain_graph=True)
                        for zp, hp in zip(zv[i], hv):
                            zp.add_(hp, alpha=hs[i])
                        del hv, dot
                        if fs[i] != 0:
                            Zs[i].add_(u, alpha=fs[i] * nrm * nrm * ua)
                    del g, u
                del lp
        else:
            for z, _, _, _ in ents:
                u, nrm = self._u(self.cache[k]["real"][z])
                for i in range(S):
                    dots[i][z] = float(u @ alphas[i]) * nrm
                    if alpha_dirs[i] is not None:
                        dots_dir[i][z] = float(u @ alpha_dirs[i]) * nrm
                del u
        for e, _, _, fs in fents:
            u, nrm = self._u(self.cache[k]["fresh"][e])
            for i in range(S):
                if fs[i] != 0:
                    Zs[i].add_(u, alpha=fs[i] * nrm * nrm * float(u @ alphas[i]))
            del u
        return dots, dots_dir

    def event_grad(self, k, z):
        """grad lp_z at theta_k (flat), or None when the event is not this worker's."""
        h, _, _, mine = self._step(k)
        if z not in mine:
            return None
        self._apply(k)
        lp = M.lp_fn(self.model, self.pad_id, [h["token_ids"][z]], [h["prompt_lengths"][z]],
                     [h["response_lengths"][z]], self.device)()
        g = torch.autograd.grad(lp[0], self.params)
        return torch.cat([gp.reshape(-1) for gp in g])

    def curvature(self, k, c, hs, scale=1.0):
        """Second-order curvature of step k's batch gradient (Algorithm 3's q), summed over this worker's events:
        per event z with weight w = scale * (-A_z / T) and loss L = w lp_z, and per vector r in hs:
        q = f^2 h + 2 f s + r . grad(s + h f), with u = grad lp, v = grad(grad L . c), h = c . grad L, s = r . v,
        f = r . u. Returns a float64 array (len(hs),)."""
        h, T, A, mine = self._step(k)
        self._apply(k)
        q = np.zeros(len(hs))
        cv = SW.param_views(c, self.params)
        rv = [SW.param_views(r, self.params) for r in hs]
        for fn, ents in self._mb(h, [(z, z, 0.0, 0.0) for z in mine], self.hbs):
            lp = fn()
            for j, z, _, _ in ents:
                w = scale * (-A[z] / T)
                u = torch.autograd.grad(lp[j], self.params, retain_graph=True, create_graph=True)
                uc = sum((up * cp).sum() for up, cp in zip(u, cv))
                v = torch.autograd.grad(uc, self.params, retain_graph=True, create_graph=True)
                hh = w * float(uc)
                for i, r in enumerate(rv):
                    s = w * sum((vp * rp).sum() for vp, rp in zip(v, r))
                    f = sum((up * rp).sum() for up, rp in zip(u, r))
                    dd = torch.autograd.grad(s + hh * f, self.params, retain_graph=True)
                    q[i] += float(f.detach()) ** 2 * hh + 2 * float(f.detach()) * float(s.detach()) \
                        + float(sum((dp * rp).sum() for dp, rp in zip(dd, r)))
                    del s, f, dd
                del u, uc, v
            del lp
        return q


def worker_main(gid, n_workers, config, checkpoint_dir, history, fresh, task_q, result_q, bufs_alpha, bufs_dir,
                bufs_out, opts):
    """Spawned process: a StepWorker on cuda:gid serving tasks from task_q; d-vectors cross through shared memory
    (bufs_alpha / bufs_dir: one per slot; bufs_out: this worker's output per slot)."""
    try:
        device = f"cuda:{gid}"
        torch.cuda.set_device(device)
        w = StepWorker(config, checkpoint_dir, history, fresh, gid, n_workers, device, mode=opts["mode"],
                       batch_size=opts["batch_size"], hvp_batch_size=opts["hvp_batch_size"])
        result_q.put(("ready", gid, None, w.d))
        while True:
            task = task_q.get()
            if task is None:
                break
            kind, k = task[0], task[1]
            if kind == "cache":
                result_q.put(("cache", gid, k, w.build_cache()))
            elif kind == "grad":
                bufs_out[0].copy_(w.batch_grad(k))
                result_q.put(("grad", gid, k, None))
            elif kind == "pass":
                _, _, need_Z, specs = task          # specs: [(slot, onpol, has_dir)]
                alphas = [bufs_alpha[s].to(device) for s, _, _ in specs]
                dirs = [bufs_dir[s].to(device) if hd else None for s, _, hd in specs]
                idx, dots, dots_dir, Zs = w.step_pass(k, alphas, dirs, [o for _, o, _ in specs], need_Z)
                if need_Z:
                    for (s, _, _), Z in zip(specs, Zs):
                        bufs_out[s].copy_(Z)
                result_q.put(("pass", gid, k, (idx, dots, dots_dir)))
                del alphas, dirs, Zs
            elif kind == "event_grad":
                g = w.event_grad(k, task[2])
                if g is not None:
                    bufs_out[0].copy_(g)
                result_q.put(("event_grad", gid, k, g is not None))
            elif kind == "curv":
                _, _, n_vec, scale = task           # c in slot 0's alpha buffer, the vectors in slots 1..n_vec
                c = bufs_alpha[0].to(device)
                hs = [bufs_alpha[s].to(device) for s in range(1, n_vec + 1)]
                result_q.put(("curv", gid, k, w.curvature(k, c, hs, scale)))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except Exception as e:
        import traceback
        traceback.print_exc()
        result_q.put(("error", gid, -1, f"{type(e).__name__}: {e}"))
