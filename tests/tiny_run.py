"""A tiny verl-format GRPO run for the exactness tests: a 2-layer Qwen3-architecture model with a word-level tokenizer,
a LoRA trajectory actually trained (SGD or AdamW, verl's per-micro-batch token weights, weight decay, optional
clipping), per-step adapters in verl's layout, rollout dumps and a resolved config; plus the training replay as a
differentiable function of per-event weights alpha (the ground truth the algorithms must match)."""

import json
import os

import numpy as np
import torch
import yaml

VOCAB, P, G, K = 40, 2, 2, 4          # vocabulary, prompts per step, rollouts per prompt, steps


def _register_eager64():
    """Eager attention entirely in the model's dtype (transformers' eager softmax runs in float32, and CPU's fused
    kernel has no double backward); the float64 tests use it through OPCI_ATTN_IMPL."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, eager_mask
    from transformers.models.qwen3.modeling_qwen3 import repeat_kv

    def eager64(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        k = repeat_kv(key, module.num_key_value_groups)
        v = repeat_kv(value, module.num_key_value_groups)
        w = torch.matmul(query, k.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask[:, :, :, : k.shape[-2]]
        w = torch.softmax(w, dim=-1)
        return torch.matmul(w, v).transpose(1, 2).contiguous(), w

    AttentionInterface.register("eager64", eager64)
    AttentionMaskInterface.register("eager64", eager_mask)
    os.environ["OPCI_ATTN_IMPL"] = "eager64"

    # RMSNorm and the rotary angles in the model's dtype too (transformers computes both in float32); test-only
    import transformers.models.qwen3.modeling_qwen3 as q3

    def rms_forward(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))

    def rope_forward(self, x, position_ids):
        inv = self.inv_freq[None, :, None].double().expand(position_ids.shape[0], -1, 1)
        freqs = (inv @ position_ids[:, None, :].double()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos() * self.attention_scaling).to(x.dtype), (emb.sin() * self.attention_scaling).to(x.dtype)

    q3.Qwen3RMSNorm.forward = rms_forward
    q3.Qwen3RotaryEmbedding.forward = rope_forward


_register_eager64()


def _tokenizer(path):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    tok = Tokenizer(models.WordLevel(vocab={f"t{i}": i for i in range(VOCAB)}, unk_token="t0"))
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="t1", eos_token="t2").save_pretrained(path)


def _base_model(path, seed):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=64,
                      tie_word_embeddings=True)
    m = Qwen3ForCausalLM(cfg)
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(3.0)       # larger weights: non-trivial log-probs and curvature
    m.save_pretrained(path)
    _tokenizer(path)


def _raw_config(root, run, opt, lr, wd, clip):
    optim = {"optimizer": "AdamW" if opt == "adamw" else "SGD", "lr": lr, "weight_decay": wd,
             "betas": [0.8, 0.9]}
    if opt == "adamw":
        optim["override_optimizer_config"] = {"eps": 1e-3}
    return {
        "actor_rollout_ref": {
            "model": {"path": os.path.join(root, "base"), "lora_rank": 2, "lora_alpha": 4,
                      "target_modules": ["q_proj", "v_proj", "gate_proj"]},
            "actor": {"optim": optim, "grad_clip": clip, "loss_agg_mode": "token-mean", "ppo_mini_batch_size": P,
                      "ppo_micro_batch_size_per_gpu": 2, "ppo_epochs": 1, "use_dynamic_bsz": False,
                      "shuffle": False, "policy_loss": {"loss_mode": "vanilla"}},
            "rollout": {"n": G, "temperature": 1.0}},
        "data": {"train_batch_size": P, "max_response_length": 8},
        "trainer": {"n_gpus_per_node": 1, "nnodes": 1, "balance_batch": False},
        "algorithm": {"adv_estimator": "grpo", "norm_adv_by_std_in_grpo": False},
    }


class TinyRun:
    """build() writes the run under root and records the trajectory; replay(alpha, ...) is the ground truth."""

    def __init__(self, root, opt="adamw", wd=0.1, clip=None, seed=0, fresh_steps=(1, 2), J=2):
        self.root, self.opt, self.wd, self.seed = root, opt, wd, seed
        self.clip = clip if clip is not None else 1e30
        self.run = f"tiny_{opt}"
        self.lrs = [0.05 * (1 - 0.15 * k) for k in range(K)] if opt == "adamw" else [3.0 * (1 - 0.15 * k) for k in range(K)]
        self.fresh_steps, self.J = tuple(fresh_steps), J

    # -- model ----------------------------------------------------------------------------------------------------
    def _model(self):
        from opci import verl_io
        from opci.lm.model import load_policy
        self.config = verl_io.load_config(os.path.join(self.root, "hydra", self.run, ".hydra", "config.yaml"))
        model, tok, named = load_policy(self.config, "cpu", torch.float64)
        return model, named

    def _lp(self, theta, seq, plen):
        """log pi of one sequence's response at LoRA parameters theta (flat), differentiable."""
        views, o = {}, 0
        for n, p in self.named:
            views[n] = theta[o:o + p.numel()].view(p.shape)
            o += p.numel()
        ids = torch.tensor([seq])
        logits = torch.func.functional_call(self.model, views, (ids,), {"attention_mask": torch.ones_like(ids)}).logits
        lp = torch.log_softmax(logits[0, :-1], -1).gather(1, ids[0, 1:, None])[:, 0]
        return lp[plen - 1:].sum()

    def _batch(self, rng):
        seqs, plens, rlens = [], [], []
        for _ in range(P):
            prompt = list(rng.integers(3, VOCAB, size=int(rng.integers(2, 5))))
            for _ in range(G):
                resp = list(rng.integers(3, VOCAB, size=int(rng.integers(1, 4))))
                seqs.append([int(x) for x in prompt + resp])
                plens.append(len(prompt))
                rlens.append(len(resp))
        return seqs, plens, rlens

    @staticmethod
    def _weights(adv, rlens):
        """verl's loss weights -A f / T (world 1, micro-batches of 2 rows)."""
        from opci.verl_io import token_norm_factors
        f = token_norm_factors(rlens, 1, 2)
        return -np.asarray(adv) * f / max(sum(rlens), 1)

    # -- build ----------------------------------------------------------------------------------------------------
    def build(self):
        rng = np.random.default_rng(self.seed)
        os.makedirs(os.path.join(self.root, "hydra", self.run, ".hydra"), exist_ok=True)
        _base_model(os.path.join(self.root, "base"), self.seed)
        with open(os.path.join(self.root, "hydra", self.run, ".hydra", "config.yaml"), "w") as f:
            yaml.safe_dump(_raw_config(self.root, self.run, self.opt, self.lrs[0], self.wd, self.clip), f)
        self.model, self.named = self._model()
        d = sum(p.numel() for _, p in self.named)
        torch.manual_seed(self.seed + 1)
        theta = 0.3 * torch.randn(d, dtype=torch.float64)
        self.steps = []
        for k in range(K):
            seqs, plens, rlens = self._batch(rng)
            adv = rng.normal(size=P * G)
            adv[rng.integers(0, P * G)] = 0.0            # an event with zero advantage
            self.steps.append({"seqs": seqs, "plens": plens, "rlens": rlens, "adv": adv,
                               "w": self._weights(adv, rlens)})
        self.fresh = {}
        for k in self.fresh_steps:
            seqs, plens, rlens, advs = [], [], [], []
            for _ in range(self.J):
                s, pl, rl = self._batch(rng)
                seqs += s
                plens += pl
                rlens += rl
                advs.append(rng.normal(size=P * G))
            self.fresh[k] = {"history": {"token_ids": seqs, "prompt_lengths": plens, "response_lengths": rlens},
                             "advs": np.array(advs, dtype=np.float32),
                             "T": np.array(rlens).reshape(self.J, P * G).sum(-1).astype(np.float64)}
        # train: theta_{k+1} = update(theta_k, cr_k * sum_z w_z grad lp_z(theta_k))
        self.thetas, self.cr = [theta.clone()], []
        m = torch.zeros(d, dtype=torch.float64)
        v = torch.zeros(d, dtype=torch.float64)
        for k in range(K):
            st = self.steps[k]
            th = theta.clone().requires_grad_(True)
            loss = sum(float(w) * self._lp(th, s, pl) for w, s, pl in zip(st["w"], st["seqs"], st["plens"]))
            g, = torch.autograd.grad(loss, th)
            st["g_events"] = []
            for s, pl in zip(st["seqs"], st["plens"]):
                ge, = torch.autograd.grad(self._lp(th, s, pl), th)
                st["g_events"].append(ge)
            n = float(g.norm())
            self.cr.append(min(1.0, self.clip / max(n, 1e-30)))
            g = g * self.cr[k]
            theta, m, v = self._update(theta, g, m, v, k)
            self.thetas.append(theta.clone())
        self._write(d)
        return self

    def _update(self, theta, g, m, v, k):
        lr = self.lrs[k]
        if self.opt == "sgd":
            return (1 - lr * self.wd) * theta - lr * g, m, v
        b1, b2, eps = 0.8, 0.9, 1e-3
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = m / (1 - b1 ** (k + 1)), v / (1 - b2 ** (k + 1))
        return (1 - lr * self.wd) * theta - lr * mh / (vh.sqrt() + eps), m, v

    def _write(self, d):
        from safetensors.torch import save_file
        ck = os.path.join(self.root, "checkpoints", self.run)
        for k, th in enumerate(self.thetas):
            sd, o = {}, 0
            for n, p in self.named:
                key = n.replace(".lora_A.default.weight", ".lora_A.weight").replace(".lora_B.default.weight",
                                                                                    ".lora_B.weight")
                sd[key] = th[o:o + p.numel()].view(p.shape).clone().contiguous()
                o += p.numel()
            path = os.path.join(ck, f"global_step_{k}", "actor", "lora_adapter")
            os.makedirs(path, exist_ok=True)
            save_file(sd, os.path.join(path, "adapter_model.safetensors"))
        ro = os.path.join(self.root, "rollouts", self.run)
        os.makedirs(ro, exist_ok=True)
        for k, st in enumerate(self.steps):
            with open(os.path.join(ro, f"{k + 1}.jsonl"), "w") as f:
                for s, pl, rl, a in zip(st["seqs"], st["plens"], st["rlens"], st["adv"]):
                    f.write(json.dumps({"prompt_ids": [1] * 2 + s[:pl], "prompt_length": pl,
                                        "response_ids": s[pl:] + [1], "response_length": rl,
                                        "advantages": float(a) * rl, "score": float(a),
                                        "learning_rate": self.lrs[k]}) + "\n")

    # -- ground truth -------------------------------------------------------------------------------------------------
    def replay(self, alpha, method, y):
        """y . theta_K as a function of alpha (K, P*G). method: 'onpol' (ratio surrogate: H + Pi on the realised
        batch, exact in alpha to second order), 'offpol' (Pi = 0), 'direct' (H = Pi = 0), 'augonpol' (H on the
        realised batch, Pi averaged over the realised and the fresh batches; first order only)."""
        theta = self.thetas[0].clone()
        m = torch.zeros_like(theta)
        v = torch.zeros_like(theta)
        for k in range(K):
            st = self.steps[k]
            th_rec = self.thetas[k]
            if method == "direct":
                g = sum(alpha[k, z] * float(st["w"][z]) * st["g_events"][z] for z in range(P * G))
            else:
                th = theta if theta.requires_grad else theta.clone().requires_grad_(True)
                sur = 0
                for z, (s, pl) in enumerate(zip(st["seqs"], st["plens"])):
                    w = float(st["w"][z])
                    if w == 0:
                        continue
                    lp = self._lp(th, s, pl)
                    if method == "onpol":
                        lp0 = float(self._lp(th_rec, s, pl))
                        sur = sur + alpha[k, z] * w * torch.exp(lp - lp0)
                    else:
                        sur = sur + alpha[k, z] * w * lp
                if method == "augonpol":
                    # gradient field: alpha-weighted realised gradients (H) + sum_x (w_x / R)(lp_x - lp_x(rec)) g_x(rec),
                    # whose Jacobian on the recorded trajectory is the pooled Pi over the realised + fresh batches
                    fr = self.fresh.get(k)
                    R = 1 + (fr["advs"].shape[0] if fr is not None else 0)
                    pis = [(float(st["w"][z]), s, pl) for z, (s, pl) in enumerate(zip(st["seqs"], st["plens"]))]
                    if fr is not None:
                        from opci.verl_io import token_norm_factors
                        n = P * G
                        for j in range(fr["advs"].shape[0]):
                            fac = token_norm_factors(fr["history"]["response_lengths"][j * n:(j + 1) * n], 1, 2)
                            wa = (fr["advs"][j] * fac).astype(fr["advs"].dtype)   # stored as the code stores it
                            for i in range(n):
                                e = j * n + i
                                pis.append((-float(wa[i]) / fr["T"][j],
                                            fr["history"]["token_ids"][e], fr["history"]["prompt_lengths"][e]))
                    g, = torch.autograd.grad(sur, th, create_graph=True)
                    for w, s, pl in pis:
                        if w == 0:
                            continue
                        t0 = th_rec.clone().requires_grad_(True)
                        gk, = torch.autograd.grad(self._lp(t0, s, pl), t0)
                        g = g + (w / R) * (self._lp(th, s, pl) - float(self._lp(th_rec, s, pl))) * gk
                else:
                    g, = torch.autograd.grad(sur, th, create_graph=True)
            g = g * self.cr[k]
            theta, m, v = self._update(theta, g, m, v, k)
        return y @ theta

    def exact(self, method, y, second_order=False):
        """{(k, z): I1} (and {(k, z): I2} when second_order) by autograd through the replay."""
        al = torch.ones(K, P * G, dtype=torch.float64, requires_grad=True)
        f = self.replay(al, method, y)
        g1, = torch.autograd.grad(f, al, create_graph=second_order)
        I1 = {(k, z): float(g1[k, z]) for k in range(K) for z in range(P * G)}
        if not second_order:
            return I1
        I2 = {}
        for k in range(K):
            for z in range(P * G):
                if self.steps[k]["w"][z] == 0:
                    continue
                I2[(k, z)] = -0.5 * float(torch.autograd.grad(g1[k, z], al, retain_graph=True)[0][k, z])
        return I1, I2
