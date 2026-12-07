"""Second-order influences of sampled events (Algorithm 3; gradient descent is its special case phi_1 = 1,
phi_2 = psi_1 = psi_2 = 0, beta_1 = beta_2 = 0, which is Algorithm 2).

The backward sweep of Algorithm 1 (OnPol) runs once, recording the adjoint c_t and z_t of every step; a forward pass
then carries, per sampled event e = (k, z), the first-order parameter perturbation h_e and AdamW's running mu, nu, xi,
and accumulates sigma_e from (i) the curvature of each later step's batch gradient along h_e and (ii) the curvature
of the AdamW update in its gradients. I_2(e) = sigma_e / 2, the second-order term of the removal's effect on y.theta_K
(Appendix H's I_{f;2}). Cost: one backward sweep plus, per step, one curvature pass and one (H + Pi) product per active
event: O(|E| K B) in Hessian-vector-product units, so this is a sampled diagnostic. Clipping enters through each
step's frozen clip ratio, as in the first-order sweep."""

import time

import torch

from . import sweep as SW
from .optim import adam_curvature_factors


def second_order(backend, opt, y, events, *, log=print):
    """events: [(k, z)] (0-based step, event index; events with zero advantage have zero influence). Returns
    {(k, z): {"I1": first-order influence, "I2": second-order term, "abs_ratio": |I2| / |I1|}}."""
    events = sorted({(int(k), int(z)) for k, z in events})
    for k, z in events:
        if backend.advantages(k)[z] == 0.0:
            raise ValueError(f"event {(k, z)} has zero advantage (zero influence); sample events with A != 0")
    K = backend.K
    k_lo = min(k for k, _ in events)
    t0 = time.time()
    pre = SW.Prepass(backend, opt, k_start=k_lo, keep_moments=True, dtype=getattr(backend, "dtype", torch.float32),
                      log=log)
    c, zz = {}, {}

    def record(k, i, alpha, z_k):
        c[k] = alpha.detach().clone()
        zz[k] = z_k.detach().clone()

    try:
        res = SW.adjoint_sweep_multi(backend, [{"y": y, "onpol": "realized", "direct": False}], opt, k_start=k_lo,
                                     prepass=pre, record=record, log=log)[0]
        lrs = [float(backend.lr(k)) for k in range(K)]
        cr, wd = pre.cr, opt.weight_decay
        zero = torch.zeros(backend.d, dtype=pre.dtype)
        h = {e: zero.clone() for e in events}
        mu = {e: zero.clone() for e in events}
        nu = {e: zero.clone() for e in events}
        xi = {e: zero.clone() for e in events}
        sig = {e: 0.0 for e in events}
        for t in range(k_lo, K):
            act = [e for e in events if e[0] < t]
            if act and t > k_lo:
                q = backend.curvature(t, c[t], [h[e] for e in act], scale=cr[t])
                for e, qe in zip(act, q):
                    sig[e] -= float(qe)
            gc = pre.kept[t][0]
            if opt.adam:
                p1, p2, s1, s2 = adam_curvature_factors(*pre.moments[t], t, opt)
            else:
                p1, p2, s1, s2 = 1.0, 0.0, 0.0, 0.0
            mine = [e for e in events if e[0] <= t]
            later = [e for e in mine if e[0] < t]
            hps = backend.hp_multi(t, [h[e] for e in later]) if later else []
            dmap = {e: cr[t] * Z for e, Z in zip(later, hps)}
            for e in mine:
                if e[0] == t:
                    A_z, T_k = backend.advantages(t)[e[1]], backend.T(t)
                    dmap[e] = (cr[t] * (-A_z / T_k)) * backend.event_grad(t, e[1]).to(pre.dtype)
                d = dmap[e]
                mu[e] = opt.mu1 * mu[e] + d
                nu[e] = opt.mu2 * nu[e] + gc * d
                xi[e] = opt.mu2 * xi[e] + d ** 2
                sig[e] += float(zz[t] @ (s2 * nu[e] ** 2 - s1 * mu[e] * nu[e] - p2 * xi[e]))
                h[e] = (1 - lrs[t] * wd) * h[e] - lrs[t] * (p1 * mu[e] - p2 * nu[e])
            log(f"  [second order] step {t}: {len(mine)} events active ({time.time() - t0:.0f}s)")
    finally:
        pre.close()
    out = {}
    for e in events:
        I1 = float(res["scores"][e[0]][e[1]])
        I2 = 0.5 * sig[e]
        out[e] = {"I1": I1, "I2": I2, "abs_ratio": abs(I2) / max(abs(I1), 1e-300)}
    return out
