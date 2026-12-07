"""The training run's optimiser, as the influence sweep needs it (SGD or AdamW, decoupled weight decay, clipping)."""

import math
from dataclasses import dataclass

import torch


@dataclass
class OptSpec:
    adam: bool                 # AdamW; False = plain SGD (no momentum)
    mu1: float = 0.0           # beta1
    mu2: float = 0.0           # beta2
    eps: float = 1e-8
    weight_decay: float = 0.0
    bias_correction: bool = True
    grad_clip: float = math.inf

    def __post_init__(self):
        if not self.adam and self.mu1 != 0.0:
            raise NotImplementedError("SGD with momentum is not supported")


def opt_spec_from_config(config):
    """OptSpec from verl_io.load_config's dict."""
    adam = bool(config["adam"])
    clip = config.get("grad_clip")
    return OptSpec(adam=adam, mu1=float(config["beta1"]) if adam else 0.0,
                   mu2=float(config["beta2"]) if adam else 0.0, eps=float(config.get("eps", 1e-8)),
                   weight_decay=float(config.get("weight_decay", 0.0)), bias_correction=adam,
                   grad_clip=float(clip) if clip is not None else math.inf)


def adam_factors(m_raw, v_raw, k, opt, out=None):
    """phi_1 (A) and phi_2 (B) of Algorithm 1 at 0-based step k, zero-guarded (B = 0 where v = 0):
    A = (1-mu1)/bc1 / (sqrt(v_hat)+eps),  B = (1-mu2)/bc2 * m_hat / ((sqrt(v_hat)+eps)^2 * sqrt(v_hat)).
    out: buffers (A, B, t1, t2) to write into (allocated when None)."""
    bc1 = (1 - opt.mu1 ** (k + 1)) if (opt.bias_correction and opt.mu1 > 0) else 1.0
    bc2 = 1 - opt.mu2 ** (k + 1)
    A, B, t1, t2 = out if out is not None else tuple(torch.empty_like(v_raw) for _ in range(4))
    torch.div(v_raw, bc2, out=t1).sqrt_()                       # sqrt(v_hat)
    torch.add(t1, opt.eps, out=t2)                              # denom
    torch.reciprocal(t2, out=A).mul_((1 - opt.mu1) / bc1)       # c / denom (Python's c / t is t.reciprocal() * c)
    t1.masked_fill_(~(t1 > 0), float("inf"))                   # zero guard: B = 0 where v = 0
    torch.div(m_raw, bc1, out=B).mul_((1 - opt.mu2) / bc2)      # c2 * m_hat
    B.div_(t2.pow_(2).mul_(t1))
    return A, B


def adam_curvature_factors(m_raw, v_raw, k, opt):
    """phi_1, phi_2, psi_1, psi_2 of Algorithm 3 at 0-based step k (zero-guarded where v = 0)."""
    bc1 = (1 - opt.mu1 ** (k + 1)) if (opt.bias_correction and opt.mu1 > 0) else 1.0
    bc2 = 1 - opt.mu2 ** (k + 1)
    m, v = m_raw / bc1, v_raw / bc2
    s = v.sqrt()
    zero = s == 0
    inv = torch.where(zero, torch.zeros_like(s), 1 / torch.where(zero, torch.ones_like(s), s))
    B1, B2 = (1 - opt.mu1) / bc1, (1 - opt.mu2) / bc2
    e = opt.eps
    return (B1 / (s + e), B2 * m / (s + e) ** 2 * inv, 2 * B1 * B2 / (s + e) ** 2 * inv,
            B2 ** 2 * (3 * s + e) * m / (s + e) ** 3 * inv ** 3)


def vector_norm(x):
    """||x|| with fp64 accumulation over chunks (fp32 x.norm() on CPU is ~10% low at d = 6e8 in torch 2.9)."""
    return math.sqrt(sum(float(c.square().sum(dtype=torch.float64)) for c in x.reshape(-1).split(1 << 24)))
