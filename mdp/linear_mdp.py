"""The linear-MDP experiments of the paper (Section 5.1): a linear contextual MDP, an RNN policy trained with GRPO
(AdamW, cosine schedule, clipping), vectorised over training seeds; the influence methods (OnPol, OffPol, Direct,
TracIn, IF); paired ablation retraining for ground truth (Figure 3); influence-based interventions (Figure 4).
Run through mdp/run.py, which fixes the paper's settings."""
import dataclasses
import math
import os

import torch

# --setup_rng_cpu: draw the MDP instance, theta_0 and the state-pool permutation from CPU generators,
# so a --gpu run uses the same instance as CPU runs (CUDA streams differ per seed). Rollouts stay on device.
_SETUP_RNG_CPU = False


def _setup_gen(seed):
    dev = "cpu" if _SETUP_RNG_CPU else torch.get_default_device()
    return torch.Generator(device=dev).manual_seed(seed)


def _state_pool_perm(n_states, n_effective, state_seed, state_gen):
    """Fixed cycling permutation; consumes state_gen exactly as before unless --setup_rng_cpu."""
    gen = _setup_gen(state_seed) if _SETUP_RNG_CPU else state_gen
    return torch.randperm(n_states, generator=gen, device=gen.device)[:n_effective].to(
        torch.get_default_device())


@dataclasses.dataclass
class EnvConfig:
    n_states: int = 6400      # total state pool
    feature_dim: int = 8      # x_s ∈ R^d
    horizon: int = 4          # rollout length H
    n_actions: int = 4        # action vocab K
    seed: int = 0             # for x_s, W
    sparse_scoring: bool = False  # if True, only 1 correct action per (s,t)
    # Constrained decoding, mirroring the attribution pipeline:
    #   allowed_actions is None       -> no masking (unconstrained).
    #   allowed_actions set, constrained_positions None
    #       -> STATIC: mask all H timesteps (matches pipeline with
    #          allowed_token_ids set, think_end_token_id=None).
    #   allowed_actions set, constrained_positions=[t1, ...]
    #       -> THINK-THEN-CONSTRAIN: mask only these timesteps (matches
    #          pipeline with both allowed_token_ids and think_end_token_id
    #          set; the pipeline masks one position — the answer token —
    #          which here we specify directly by timestep index).
    allowed_actions: "list[int] | None" = None
    constrained_positions: "list[int] | None" = None
    # JackpotMDP "arm hacking" extension. When jackpot_value > 0, a single
    # fixed action sequence `a_bonus` of length `horizon` gives an extra
    # +jackpot_value reward (universal across states; bifurcation-regime
    # rare since p_random = (1/A)^H). Default 0 = disabled (no behavior change).
    jackpot_value: float = 0.0
    # n_states_base < n_states: draw the base instance exactly as with n_states=n_states_base (x, W, x_eval,
    # x_warmup), then append the extra states from the same stream, so the base states and the task are unchanged.
    n_states_base: "int | None" = None


class LinearContextualMDP:
    """Multi-step linear contextual MDP.

    Each state s has a feature vector x_s ∈ R^d. A fixed ground-truth weight
    tensor W ∈ R^{H × K × d} defines the per-step scoring function:
        score[s, t, a] = ⟨x_s, W[t, a, :]⟩
    The agent only observes the total reward R(τ; s) = Σ_t score[s, t, a_t].
    Per-step scores are hidden, mirroring how LM training only sees end-of-
    trajectory reward.

    When sparse_scoring=True, reward is instead:
        R(τ; s) = Σ_t 1[a_t == correct_action(s, t)]
    where correct_action(s, t) = argmax_a ⟨x_s, W[t, a]⟩. Only 1 correct
    action per (state, timestep), score = 1 if correct, 0 otherwise. This
    mirrors MMLU-style binary per-position scoring and naturally creates
    zero-advantage events (all-correct or all-incorrect rollout groups).
    """

    def __init__(self, cfg: EnvConfig, n_eval=64, n_warmup=256):
        self.cfg = cfg
        gen = _setup_gen(cfg.seed)
        dev = torch.get_default_device()
        n_base = cfg.n_states if cfg.n_states_base is None else cfg.n_states_base
        if not 0 < n_base <= cfg.n_states:
            raise ValueError(f"n_states_base={n_base} must be in (0, n_states={cfg.n_states}]")
        self.x = torch.randn(n_base, cfg.feature_dim, generator=gen,
                             dtype=torch.float64, device=gen.device).to(dev)
        # W determines the scoring function (and the correct action in sparse mode)
        self.W = torch.randn(cfg.horizon, cfg.n_actions, cfg.feature_dim,
                             generator=gen, dtype=torch.float64, device=gen.device).to(dev)
        self.W *= 1.0 / math.sqrt(cfg.feature_dim)
        # Held-out eval states (disjoint from training pool, for generalization check)
        self.x_eval = torch.randn(n_eval, cfg.feature_dim, generator=gen,
                                  dtype=torch.float64, device=gen.device).to(dev)
        # Warmup state pool (disjoint from both x and x_eval, same Gaussian
        # distribution). Used by --warmup_k to initialize (m, v) without
        # touching training/eval data.
        self.x_warmup = torch.randn(n_warmup, cfg.feature_dim, generator=gen,
                                    dtype=torch.float64, device=gen.device).to(dev)
        if n_base < cfg.n_states:
            extra = torch.randn(cfg.n_states - n_base, cfg.feature_dim, generator=gen,
                                dtype=torch.float64, device=gen.device).to(dev)
            self.x = torch.cat([self.x, extra], dim=0)
        # JackpotMDP: a single fixed action sequence that gives bonus reward.
        # Drawn deterministically (separate seed) so it doesn't depend on the
        # other env structure. Universal across states.
        if cfg.jackpot_value > 0.0:
            jp_gen = torch.Generator(device=torch.get_default_device()).manual_seed(cfg.seed + 7777)
            self.a_bonus = torch.randint(0, cfg.n_actions, (cfg.horizon,),
                                          generator=jp_gen, dtype=torch.long)
        else:
            self.a_bonus = None

    def _reward_for_x(self, x, action_seq):
        """Reward given raw feature vector x (not a state_idx into self.x).
        Used by the warmup pass over self.x_warmup."""
        if self.cfg.sparse_scoring:
            correct = self._correct_actions(x)
            r = float((action_seq == correct).sum())
        else:
            H = action_seq.shape[0]
            W_picked = self.W[torch.arange(H), action_seq]
            r = (W_picked * x).sum()
        if self.a_bonus is not None and torch.equal(action_seq, self.a_bonus):
            r = r + self.cfg.jackpot_value
        return r

    def _correct_actions(self, x):
        """For sparse mode: correct action at each timestep given feature x.
        Returns (H,) LongTensor."""
        scores = self.W @ x                                    # (H, K)
        return scores.argmax(dim=-1)                            # (H,)

    def reward(self, state_idx, action_seq):
        """Compute reward for a rollout."""
        x = self.x[state_idx]
        if self.cfg.sparse_scoring:
            correct = self._correct_actions(x)
            r = float((action_seq == correct).sum())
        else:
            H = action_seq.shape[0]
            W_picked = self.W[torch.arange(H), action_seq]         # (H, d)
            r = (W_picked * x).sum()
        if self.a_bonus is not None and torch.equal(action_seq, self.a_bonus):
            r = r + self.cfg.jackpot_value
        return r

    def reward_batched(self, state_idx_b, actions_nbh):
        """Vectorized reward over a leading (N,) seed dim and (B,) event dim.

        Args:
            state_idx_b: (B,) LongTensor of state indices.
            actions_nbh: (N, B, H) LongTensor of action sequences.
        Returns:
            (N, B) Tensor of per-seed per-event rewards.
        """
        x_b = self.x[state_idx_b]                              # (B, d_feat)
        N, B, H = actions_nbh.shape
        if self.cfg.sparse_scoring:
            scores = torch.einsum('hac,bc->bha', self.W, x_b)  # (B, H, K)
            correct = scores.argmax(dim=-1)                     # (B, H)
            match = (actions_nbh == correct.unsqueeze(0))       # (N, B, H)
            r = match.sum(dim=2).to(self.W.dtype)               # (N, B)
        else:
            # Dense scoring: per-step picked weights · x
            H_idx = torch.arange(H).view(1, 1, H).expand(N, B, H)   # (N, B, H)
            W_picked = self.W[H_idx, actions_nbh]                   # (N, B, H, d_feat)
            r = (W_picked * x_b.unsqueeze(0).unsqueeze(2)).sum(dim=(2, 3))   # (N, B)
        if self.a_bonus is not None:
            # Mark events where action_seq matches a_bonus universally.
            is_bonus = (actions_nbh == self.a_bonus.view(1, 1, H)).all(dim=2)  # (N, B)
            r = r + self.cfg.jackpot_value * is_bonus.to(r.dtype)
        return r

    def optimal_reward(self, state_idx):
        """Closed-form max-reward policy: at each t, argmax_a ⟨x_s, W[t,a]⟩."""
        x = self.x[state_idx]
        if self.cfg.sparse_scoring:
            return float(self.cfg.horizon)  # all correct = H
        scores = self.W @ x                                    # (H, K)
        return scores.max(dim=-1).values.sum().item()

    def random_reward_expectation(self, state_idx):
        """Expected reward of the uniform-random policy."""
        x = self.x[state_idx]
        if self.cfg.sparse_scoring:
            return float(self.cfg.horizon) / self.cfg.n_actions  # H/K
        scores = self.W @ x                                    # (H, K)
        return scores.mean(dim=-1).sum().item()

    def evaluate(self, theta_flat, layout, n_rollouts=16, use_eval_states=True):
        """Evaluate mean reward on held-out (or training) states.

        Samples n_rollouts per state, returns (mean_reward, mean_optimal, mean_random, frac).
        """
        x_set = self.x_eval if use_eval_states else self.x
        n = x_set.shape[0]
        gen = torch.Generator(device=torch.get_default_device()).manual_seed(9999)
        total_r = 0.0
        total_opt = 0.0
        total_rand = 0.0
        count = 0
        for i in range(n):
            x = x_set[i]
            if self.cfg.sparse_scoring:
                opt_r = float(self.cfg.horizon)
                rand_r = float(self.cfg.horizon) / self.cfg.n_actions
            else:
                scores = self.W @ x  # (H, K)
                opt_r = scores.max(dim=-1).values.sum().item()
                rand_r = scores.mean(dim=-1).sum().item()
            for _ in range(n_rollouts):
                a = rnn_sample(theta_flat, layout, x,
                               self.cfg.n_actions, self.cfg.horizon, gen)
                r = self.reward_from_x(x, a)
                total_r += r
            total_opt += opt_r
            total_rand += rand_r
            count += 1
        mean_r = total_r / (count * n_rollouts)
        mean_opt = total_opt / count
        mean_rand = total_rand / count
        frac = (mean_r - mean_rand) / max(mean_opt - mean_rand, 1e-12)
        return mean_r, mean_opt, mean_rand, frac

    def reward_from_x(self, x, action_seq):
        """Reward given feature vector x directly (not state index)."""
        if self.cfg.sparse_scoring:
            correct = self._correct_actions(x)
            return float((action_seq == correct).sum())
        H = action_seq.shape[0]
        W_picked = self.W[torch.arange(H), action_seq]
        return (W_picked * x).sum().item()


def make_theta_layout(feature_dim, hidden_dim, embed_dim, n_actions):
    layout = {}
    offset = 0

    def add(name, shape):
        nonlocal offset
        n = math.prod(shape)
        layout[name] = (offset, offset + n, shape)
        offset += n

    add("state_proj", (feature_dim, hidden_dim))   # x_s @ state_proj → h_init
    add("W_h", (hidden_dim, hidden_dim))           # recurrent
    add("W_i", (embed_dim, hidden_dim))            # prev-action input
    add("b_h", (hidden_dim,))                      # bias
    add("W_out", (hidden_dim, n_actions))          # logits projection
    add("E_a", (n_actions, embed_dim))             # action embeddings
    add("e_BOS", (embed_dim,))                     # BOS embedding (t=0)
    layout["_total"] = offset
    return layout


def init_theta(layout, seed=1, dtype=torch.float64):
    """Tiny random init. Small scale to keep dynamics tame at lr=0.1."""
    gen = _setup_gen(seed)
    flat = torch.zeros(layout["_total"], dtype=dtype)
    for name, value in layout.items():
        if name.startswith("_"):
            continue
        start, end, shape = value
        n_in = shape[0] if len(shape) > 1 else 1
        scale = 0.5 / math.sqrt(max(n_in, 1))
        flat[start:end] = scale * torch.randn(end - start, generator=gen, dtype=dtype,
                                              device=gen.device).to(flat.device)
    return flat


def unpack(theta_flat, layout):
    if "_lora" in layout:
        return _unpack_lora(theta_flat, layout, layout["_lora"])
    out = {}
    for name, value in layout.items():
        if name.startswith("_"):
            continue
        start, end, shape = value
        out[name] = theta_flat[start:end].view(shape)
    return out


_LORA_BASE_CACHE = {}


def make_lora_layout(full_layout, theta_base, targets, rank, alpha):
    """Layout of the trainable LoRA vector: per target matrix W (in x out) of `full_layout`, A (in x rank)
    and B (rank x out), W = W_base + (alpha / rank) A @ B; every other block stays at theta_base."""
    layout, offset = {}, 0
    for name in targets:
        assert name in full_layout and len(full_layout[name][2]) == 2, f"LoRA target {name!r} is not a matrix"
        n_in, n_out = full_layout[name][2]
        for part, shape in (("A", (n_in, rank)), ("B", (rank, n_out))):
            layout[f"{name}.lora_{part}"] = (offset, offset + shape[0] * shape[1], shape)
            offset += shape[0] * shape[1]
    layout["_total"] = offset
    layout["_lora"] = {"base": theta_base.detach().clone(), "full_layout": full_layout,
                       "targets": tuple(targets), "rank": rank, "scale": alpha / rank}
    return layout


def init_lora_params(layout, seed, dtype=torch.float64):
    """PEFT init: A ~ U(-1/sqrt(in), 1/sqrt(in)) (kaiming_uniform with a = sqrt(5)), B = 0."""
    gen = _setup_gen(seed)
    flat = torch.zeros(layout["_total"], dtype=dtype)
    for name in layout["_lora"]["targets"]:
        start, end, (n_in, _) = layout[f"{name}.lora_A"]
        u = torch.rand(end - start, generator=gen, dtype=dtype, device=gen.device).to(flat.device)
        flat[start:end] = (2 * u - 1) / math.sqrt(n_in)
    return flat


def apply_lora(layout, theta_init, train_cfg):
    """With train_cfg.lora_rank > 0, the full init becomes the frozen base and the trained vector the LoRA
    factors; otherwise (layout, theta_init) are returned unchanged."""
    if not getattr(train_cfg, "lora_rank", 0):
        return layout, theta_init
    targets = [t.strip() for t in train_cfg.lora_targets.split(",") if t.strip()]
    lora_layout = make_lora_layout(layout, theta_init, targets, train_cfg.lora_rank, train_cfg.lora_alpha)
    return lora_layout, init_lora_params(lora_layout, train_cfg.lora_init_seed, dtype=theta_init.dtype)


def _lora_base(lora, ref):
    """The frozen base on ref's device/dtype (cached; the source tensor is kept alive with its copy)."""
    key = (id(lora["base"]), ref.device, ref.dtype)
    if key not in _LORA_BASE_CACHE:
        _LORA_BASE_CACHE[key] = (lora["base"], lora["base"].to(device=ref.device, dtype=ref.dtype))
    return _LORA_BASE_CACHE[key][1]


def _unpack_lora(theta_flat, layout, lora):
    out = unpack(_lora_base(lora, theta_flat), lora["full_layout"])
    for name in lora["targets"]:
        a0, a1, sa = layout[f"{name}.lora_A"]
        b0, b1, sb = layout[f"{name}.lora_B"]
        out[name] = out[name] + lora["scale"] * (theta_flat[a0:a1].view(sa) @ theta_flat[b0:b1].view(sb))
    return out


def _unpack_seeds_lora(theta_stack, layout, lora):
    N = theta_stack.shape[0]
    full = unpack(_lora_base(lora, theta_stack), lora["full_layout"])
    out = {name: v.unsqueeze(0).expand(N, *v.shape) for name, v in full.items()}
    for name in lora["targets"]:
        a0, a1, sa = layout[f"{name}.lora_A"]
        b0, b1, sb = layout[f"{name}.lora_B"]
        out[name] = full[name].unsqueeze(0) + lora["scale"] * torch.bmm(
            theta_stack[:, a0:a1].reshape(N, *sa), theta_stack[:, b0:b1].reshape(N, *sb))
    return out


def _build_constrained_mask(n_actions, allowed_actions, dtype):
    """Build an additive logit mask: 0 on allowed actions, -inf elsewhere.
    Mirrors the pipeline's `mask[allowed_token_ids] = 0.0; else -inf`."""
    mask = torch.full((n_actions,), float('-inf'), dtype=dtype)
    idx = torch.as_tensor(list(allowed_actions), dtype=torch.long)
    mask[idx] = 0.0
    return mask


def rnn_log_pi_batched(theta_flat, layout, x_batch, action_batch,
                        allowed_actions=None, constrained_positions=None):
    """Batched version of rnn_log_pi — same math, but evaluates B events' log-probs
    in a single forward pass.

    Args:
        x_batch: (B, feature_dim) per-event state features.
        action_batch: (B, H) per-event action sequences.

    Returns:
        (B,) tensor of log-probs, retaining autograd graph to theta_flat.
    """
    p = unpack(theta_flat, layout)
    B, H = action_batch.shape
    h = torch.tanh(x_batch @ p["state_proj"] + p["b_h"])       # (B, hidden_dim)
    total = torch.zeros(B, dtype=theta_flat.dtype,
                        device=theta_flat.device if theta_flat.is_cuda else None)
    n_actions = p["W_out"].shape[1]

    if allowed_actions is not None:
        allowed_mask = _build_constrained_mask(
            n_actions, allowed_actions, theta_flat.dtype,
        )
        pos_set = (set(int(t) for t in constrained_positions)
                   if constrained_positions is not None else None)

    for t in range(H):
        if t == 0:
            a_prev_emb = p["e_BOS"].unsqueeze(0).expand(B, -1)  # (B, embed_dim)
        else:
            a_prev_emb = p["E_a"][action_batch[:, t - 1]]       # (B, embed_dim)
        if t > 0:
            h = torch.tanh(h @ p["W_h"] + a_prev_emb @ p["W_i"] + p["b_h"])
        logits = h @ p["W_out"]                                 # (B, n_actions)
        if allowed_actions is not None and (pos_set is None or t in pos_set):
            logits = logits + allowed_mask  # broadcast (n_actions,) over B
        step_target = action_batch[:, t]                        # (B,)
        step_lp = logits.gather(1, step_target.unsqueeze(1)).squeeze(1) \
                  - torch.logsumexp(logits, dim=-1)
        total = total + step_lp
    return total


def rnn_log_pi(theta_flat, layout, x_s, action_seq,
               allowed_actions=None, constrained_positions=None):
    """log π_θ(action_seq | x_s) summed over the H positions of the rollout.

    allowed_actions: optional iterable of allowed action IDs. When set,
        logits at the constrained timesteps are masked to -inf outside
        this set before softmax (matches pipeline's `shifted_logits +=
        allowed_mask` in forward_log_probs).
    constrained_positions: list/set of timestep indices to mask. If None
        and allowed_actions is set, every timestep is masked (static
        constraint). If both set, only those timesteps are masked
        (think-then-constrain analog).
    """
    p = unpack(theta_flat, layout)
    h = torch.tanh(x_s @ p["state_proj"] + p["b_h"])           # (hidden_dim,)
    total = theta_flat.new_zeros(())
    H = action_seq.shape[0]
    n_actions = p["W_out"].shape[1]

    if allowed_actions is not None:
        allowed_mask = _build_constrained_mask(
            n_actions, allowed_actions, theta_flat.dtype,
        )
        pos_set = (set(int(t) for t in constrained_positions)
                   if constrained_positions is not None else None)

    for t in range(H):
        if t == 0:
            a_prev_emb = p["e_BOS"]
        else:
            a_prev_emb = p["E_a"][action_seq[t - 1]]
        if t > 0:
            h = torch.tanh(h @ p["W_h"] + a_prev_emb @ p["W_i"] + p["b_h"])
        logits = h @ p["W_out"]                                # (n_actions,)
        if allowed_actions is not None and (pos_set is None or t in pos_set):
            logits = logits + allowed_mask
        total = total + logits[action_seq[t]] - torch.logsumexp(logits, dim=-1)
    return total


def rnn_sample(theta_flat, layout, x_s, n_actions, horizon, generator,
               allowed_actions=None, constrained_positions=None):
    """Sample one rollout on-policy under π_θ. Returns the action sequence.

    Respects constrained decoding if allowed_actions is set: at constrained
    timesteps, samples only from the allowed action set. Matches the
    pipeline's vLLM-side logit-processor behavior so that training data
    is consistent with the log-prob computation.
    """
    with torch.no_grad():
        p = unpack(theta_flat, layout)
        h = torch.tanh(x_s @ p["state_proj"] + p["b_h"])
        actions = torch.zeros(horizon, dtype=torch.long)
        if allowed_actions is not None:
            allowed_mask = _build_constrained_mask(
                n_actions, allowed_actions, theta_flat.dtype,
            )
            pos_set = (set(int(t) for t in constrained_positions)
                       if constrained_positions is not None else None)
        for t in range(horizon):
            if t == 0:
                a_prev_emb = p["e_BOS"]
            else:
                a_prev_emb = p["E_a"][actions[t - 1]]
            if t > 0:
                h = torch.tanh(h @ p["W_h"] + a_prev_emb @ p["W_i"] + p["b_h"])
            logits = h @ p["W_out"]
            if allowed_actions is not None and (pos_set is None or t in pos_set):
                logits = logits + allowed_mask
            probs = torch.softmax(logits, dim=-1)
            a = torch.multinomial(probs, num_samples=1, generator=generator)[0]
            actions[t] = a
        return actions


def _mask_kwargs(env_cfg):
    """Extract constraint kwargs from an EnvConfig for rnn_log_pi / rnn_sample."""
    return dict(
        allowed_actions=env_cfg.allowed_actions,
        constrained_positions=env_cfg.constrained_positions,
    )


def _token_norm(train_cfg, env_cfg):
    """Loss normalizer: total_tokens = B · H by default, or 1 when
    train_cfg.no_token_norm is set (per-trajectory loss = -A log π, with no
    /T scaling). Used by every function that builds the GRPO loss to keep the
    pipeline consistent under the no_token_norm flag.
    """
    if getattr(train_cfg, "no_token_norm", False):
        return 1
    return (train_cfg.state_batch_size * train_cfg.rollout_n
            * env_cfg.horizon)


def unpack_seeds(theta_stack, layout):
    """theta_stack: (N, d). Returns dict of per-param tensors with leading (N,) dim."""
    if "_lora" in layout:
        return _unpack_seeds_lora(theta_stack, layout, layout["_lora"])
    out = {}
    for name, value in layout.items():
        if name.startswith("_"):
            continue
        start, end, shape = value
        out[name] = theta_stack[:, start:end].view(-1, *shape)
    return out


def rnn_log_pi_seeds(theta_stack, layout, x_nb, action_nb,
                     allowed_actions=None, constrained_positions=None):
    """log π(action_nb[n, b] | x_nb[n, b]) for each seed n, event b.

    Args:
        theta_stack: (N, d).
        x_nb:        (N, B, feature_dim)
        action_nb:   (N, B, H)
    Returns: (N, B) tensor of log-probs, retaining graph to theta_stack.
    """
    p = unpack_seeds(theta_stack, layout)
    N, B, H = action_nb.shape
    # h = tanh(x @ state_proj + b_h), batched over N,B
    #   x_nb:        (N, B, F);  state_proj: (N, F, hidden)
    #   bmm → (N, B, hidden); b_h: (N, hidden) broadcast as (N, 1, hidden)
    h = torch.tanh(torch.bmm(x_nb, p["state_proj"]) + p["b_h"].unsqueeze(1))
    total = torch.zeros(N, B, dtype=theta_stack.dtype, device=theta_stack.device)
    n_actions = p["W_out"].shape[-1]

    if allowed_actions is not None:
        allowed_mask = _build_constrained_mask(
            n_actions, allowed_actions, theta_stack.dtype,
        )
        pos_set = (set(int(t) for t in constrained_positions)
                   if constrained_positions is not None else None)

    # Gather per-seed embeddings E_a[n, action[n,b,t], :]
    n_idx = torch.arange(N, device=theta_stack.device).unsqueeze(1).expand(N, B)
    for t in range(H):
        if t == 0:
            # e_BOS: (N, embed). Expand to (N, B, embed).
            a_prev_emb = p["e_BOS"].unsqueeze(1).expand(-1, B, -1)
        else:
            # E_a: (N, n_actions, embed); pick E_a[n, action[n,b,t-1]]
            prev_action = action_nb[:, :, t - 1]                           # (N, B)
            a_prev_emb = p["E_a"][n_idx, prev_action]                      # (N, B, embed)
        if t > 0:
            h = torch.tanh(
                torch.bmm(h, p["W_h"])
                + torch.bmm(a_prev_emb, p["W_i"])
                + p["b_h"].unsqueeze(1)
            )
        logits = torch.bmm(h, p["W_out"])                                   # (N, B, n_actions)
        if allowed_actions is not None and (pos_set is None or t in pos_set):
            logits = logits + allowed_mask  # broadcast
        step_target = action_nb[:, :, t]                                    # (N, B)
        step_lp = logits.gather(2, step_target.unsqueeze(-1)).squeeze(-1) \
                  - torch.logsumexp(logits, dim=-1)                        # (N, B)
        total = total + step_lp
    return total


def rnn_sample_seeds(theta_stack, layout, x_nb, n_actions, horizon, generator,
                     allowed_actions=None, constrained_positions=None):
    """Sample (N, B, horizon) actions via Gumbel-max (math-identical to
    per-event multinomial). Single shared generator for reproducibility;
    each (n, b, t, a) entry gets independent Gumbel noise.
    """
    with torch.no_grad():
        p = unpack_seeds(theta_stack, layout)
        N, B, _ = x_nb.shape
        h = torch.tanh(torch.bmm(x_nb, p["state_proj"]) + p["b_h"].unsqueeze(1))
        actions = torch.zeros(N, B, horizon, dtype=torch.long)
        if allowed_actions is not None:
            allowed_mask = _build_constrained_mask(
                n_actions, allowed_actions, theta_stack.dtype,
            )
            pos_set = (set(int(t) for t in constrained_positions)
                       if constrained_positions is not None else None)
        n_idx = torch.arange(N).unsqueeze(1).expand(N, B)
        for t in range(horizon):
            if t == 0:
                a_prev_emb = p["e_BOS"].unsqueeze(1).expand(-1, B, -1)
            else:
                a_prev_emb = p["E_a"][n_idx, actions[:, :, t - 1]]
            if t > 0:
                h = torch.tanh(
                    torch.bmm(h, p["W_h"])
                    + torch.bmm(a_prev_emb, p["W_i"])
                    + p["b_h"].unsqueeze(1)
                )
            logits = torch.bmm(h, p["W_out"])                               # (N, B, K)
            if allowed_actions is not None and (pos_set is None or t in pos_set):
                logits = logits + allowed_mask
            # Gumbel(0,1) noise, shape (N, B, n_actions). Math: argmax(logits + g)
            # is equivalent to sampling from softmax(logits).
            u = torch.rand((N, B, n_actions), generator=generator,
                           dtype=theta_stack.dtype)
            g = -torch.log(-torch.log(u.clamp(min=1e-20)))
            actions[:, :, t] = (logits + g).argmax(dim=-1)
        return actions


@dataclasses.dataclass
class TrainConfig:
    state_batch_size: int = 4   # states sampled per training step
    rollout_n: int = 2          # rollouts per state (GRPO group size)
    n_train_steps: int = 4      # K
    lr: float = 0.1
    seed: int = 1               # training seed (varies across runs for ablation sanity checks)
    state_seed: int = 0         # state-pool seed (fixed across training seeds for transferability)
    n_batches: "int | None" = None  # if set, use first n_batches*state_batch_size states deterministically, cycled across epochs (GSM8K N_BATCHES analog)
    grpo_is_loss: bool = True   # use IS-ratio loss (matches verl GRPO training)
    # Optimizer: "sgd" or "adamw"
    optimizer: str = "sgd"
    mu1: float = 0.9            # AdamW β1
    mu2: float = 0.999          # AdamW β2
    weight_decay: float = 0.0   # AdamW λ
    eps: float = 1e-8           # AdamW ε
    # Diagnostic: when True, replace update = m̂/(√v̂ + ε) with update = m̂
    # everywhere (forward training AND _build_theta_K_with_beta replay AND
    # adjoint A_k/B_k). Linearizes AdamW into "bias-corrected momentum SGD"
    # so any residual T1 ≠ 0 cannot be attributed to the v̂-normalization.
    no_v_normalization: bool = False
    # Diagnostic: warm-start v with this constant (default 0 = standard AdamW).
    # With v_0=0 and μ2 close to 1, early-step v̂ ≈ g² → update ≈ sign(g),
    # the most curvature-rich regime. Setting v_init ≳ typical g² makes
    # √v̂ ≈ const for early steps → update ≈ linear in g → T1 ↓.
    v_init: float = 0.0
    # When True, override v_init with PER-COORD empirical estimate (1-μ2)·g²
    # computed from one warmup forward+backward at θ_0. This preserves AdamW's
    # per-coord scaling (each coord's effective lr matches its natural ||g||
    # magnitude), unlike a uniform v_init which over-amplifies small-g coords
    # and under-amplifies large-g coords. Strict-adjoint replay is NOT updated
    # for this path; loose adjoint (using recorded m̂, v̂) still works.
    v_init_empirical: bool = False
    # Symmetric multi-batch warmup. When >0: simulate `warmup_k` AdamW EMA
    # steps using env.x_warmup (a separate state pool disjoint from training
    # and eval). After the warmup, m and v are jointly initialized to what
    # they'd be after warmup_k normal steps with v_0=m_0=0. θ is NOT touched.
    # 0 = disabled (default). Supersedes v_init_empirical when both are set.
    warmup_k: int = 0
    # When True, drop m back to 0 after the warmup pass (only v is warmed).
    # Reproduces the old asymmetric v_init_empirical semantics, useful for
    # ablating whether m-warmup contributes to T1 magnitude.
    warmup_no_m: bool = False
    # Gradient clipping and LR schedule (noise-reduction levers)
    grad_clip: "float | None" = None  # if set, clip batch-gradient L2 norm to this value
    cosine_schedule: bool = False     # enable cosine LR annealing to min_lr_ratio * lr by step K-1
    min_lr_ratio: float = 0.001       # cosine floor as fraction of peak LR
    # Linear LR warm-up over int(warmup_ratio * K) steps from 0 (HF / verl get_cosine_schedule_with_warmup:
    # lr_k = lr * k / W for k < W, then the cosine over the remaining K - W steps). 0 = no warm-up.
    warmup_ratio: float = 0.0
    ablate_state_idxs: "frozenset[int] | None" = None  # zero advantage for these states whenever they appear
    # Continuous intervention: per-state advantage multiplier. For each (sid, scale)
    # pair, the advantage of every event at state sid is multiplied by `scale`. States not listed have scale=1.
    # Generalizes ablate_state_idxs (= scale=0) to soft / sign-flipping
    # interventions. Stored as a tuple for dataclass-hashability.
    intervention_scales: "tuple[tuple[int, float], ...] | None" = None
    # Diagnostic: when True, the per-trajectory loss is L(τ) = -A(τ) · log π(τ)
    # (no division by total_tokens). The batch loss is then -Σ A log π. Affects
    # train(), train_seeds(), _build_theta_K_with_beta(), all the per-step batch
    # HVP/Fisher utilities, the adjoint sweep, and the T1-approx algorithm —
    # so the entire pipeline runs with a CONSISTENT loss definition. Use to
    # rescale the algorithm's internal magnitudes when diagnosing T1 mismatches.
    no_token_norm: bool = False
    # GRPO advantages divided by the group's reward std as verl does: (r - mean)/(std_ddof1 + 1e-6),
    # uniform group -> 0 (= attri_bench.attribution.pi_augment.grpo_adv). Default: mean-centred only.
    adv_std_norm: bool = False
    # LoRA (opt-in, lora_rank > 0): train only low-rank factors of `lora_targets` on top of the frozen
    # init, W = W_init + (lora_alpha / lora_rank) A @ B, A PEFT kaiming-uniform, B = 0 (apply_lora).
    lora_rank: int = 0
    lora_alpha: float = 16.0
    lora_targets: str = "state_proj,W_h,W_i"
    lora_init_seed: int = 1


_GRPO_STD_EPS = 1e-6


def _lr_schedule(cfg):
    """Per-step learning rates (the single source for train(), train_seeds() and every replay).
    Without warm-up this is the original expression, so results are bit-identical."""
    K = cfg.n_train_steps
    W = int(getattr(cfg, "warmup_ratio", 0.0) * K)
    if W <= 0:
        if cfg.cosine_schedule:
            return [cfg.lr * (cfg.min_lr_ratio +
                              (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * k / max(K - 1, 1))))
                    for k in range(K)]
        return [cfg.lr] * K
    lrs = []
    for k in range(K):
        if k < W:
            lrs.append(cfg.lr * k / W)
        elif cfg.cosine_schedule:
            progress = (k - W) / max(K - W, 1)
            lrs.append(cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))))
        else:
            lrs.append(cfg.lr)
    return lrs


def _std_normalise_advantages(rewards_g, centered_g):
    """rewards_g, centered_g: (..., G) group rewards and their mean-centred advantages."""
    s = rewards_g.std(dim=-1, keepdim=True)          # unbiased (ddof=1), as verl / numpy ddof=1
    return torch.where(s > 0, centered_g / (s + _GRPO_STD_EPS), torch.zeros_like(centered_g))


def _compute_warmup_state(env, theta, layout, cfg, warmup_seed_offset=1_000_000):
    """Symmetric multi-batch warmup. Run cfg.warmup_k AdamW EMA steps using
    states from env.x_warmup (a separate pool disjoint from env.x and
    env.x_eval). θ is NOT updated; only (m, v) accumulate. Returns (m, v).

    Each batch:
      - Samples cfg.state_batch_size state features from env.x_warmup
      - Samples cfg.rollout_n actions per state via rnn_sample at θ
      - Computes batch grad g (with grad_clip if set)
      - EMA update: m ← μ1·m + (1-μ1)·g; v ← μ2·v + (1-μ2)·g²

    Uses a separate RNG (cfg.seed + offset) so warmup data doesn't correlate
    with training. Both m and v are warmed (symmetric) → at step 0 the
    AdamW update m̂/√v̂ is no longer sign-like.
    """
    env_cfg = env.cfg
    n_per_step = cfg.state_batch_size * cfg.rollout_n
    total_tokens = n_per_step * env_cfg.horizon
    n_pool = env.x_warmup.shape[0]
    d = theta.numel()
    dtype = theta.dtype
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(cfg.seed + warmup_seed_offset)

    m = torch.zeros(d, dtype=dtype)
    v = torch.zeros(d, dtype=dtype)

    for j in range(cfg.warmup_k):
        idx = torch.randint(0, n_pool, (cfg.state_batch_size,), generator=gen)
        x_states = env.x_warmup[idx]                     # (state_batch_size, fd)
        actions_all = torch.zeros(n_per_step, env_cfg.horizon, dtype=torch.long)
        rewards = torch.zeros(n_per_step, dtype=torch.float64)
        for i in range(cfg.state_batch_size):
            x_i = x_states[i]
            for r in range(cfg.rollout_n):
                ev = i * cfg.rollout_n + r
                a = rnn_sample(theta, layout, x_i, env_cfg.n_actions,
                               env_cfg.horizon, gen, **_mask_kwargs(env_cfg))
                actions_all[ev] = a
                rewards[ev] = env._reward_for_x(x_i, a)
        # GRPO advantages
        advantages = torch.zeros_like(rewards)
        for i in range(cfg.state_batch_size):
            s = slice(i * cfg.rollout_n, (i + 1) * cfg.rollout_n)
            advantages[s] = rewards[s] - rewards[s].mean()
        if cfg.adv_std_norm:
            G_ = cfg.rollout_n
            advantages = _std_normalise_advantages(rewards.view(-1, G_), advantages.view(-1, G_)).reshape(-1)
        advantages = advantages.to(dtype)

        theta_v = theta.detach().clone().requires_grad_(True)
        x_repeat = x_states.repeat_interleave(cfg.rollout_n, dim=0)
        log_pis = rnn_log_pi_batched(theta_v, layout, x_repeat, actions_all,
                                      **_mask_kwargs(env_cfg))
        loss = -(advantages * log_pis).sum() / total_tokens
        g, = torch.autograd.grad(loss, theta_v)
        g = g.detach().clone()
        if cfg.grad_clip is not None:
            g_norm = g.norm().item()
            cr = min(1.0, cfg.grad_clip / max(g_norm, 1e-30))
            if cr < 1.0:
                g = g * cr

        # EMA update on (m, v) only — θ stays at θ_init.
        m = cfg.mu1 * m + (1 - cfg.mu1) * g
        v = cfg.mu2 * v + (1 - cfg.mu2) * g * g

    if cfg.warmup_no_m:
        m = torch.zeros_like(m)
    return m, v


def train(env, theta_init, layout, train_cfg: TrainConfig):
    """Run K training steps. Records per-step state needed for both the
    autograd unroll (ground truth) and the recursive Δ(k,z) computation.

    Returns:
        history: list of K dicts, each with:
            'state_idx': (state_batch_size,) tensor of sampled state indices
            'actions':   (B, H) tensor of sampled action sequences (B = state_batch * rollout_n)
            'rewards':   (B,) tensor of per-rollout rewards
            'advantages':(B,) tensor of GRPO advantages (centered within state group)
        theta_seq: list of K+1 flat θ tensors. theta_seq[k] is the parameters
            BEFORE training step k. theta_seq[K] is the final θ^(K).
        opt_state: dict with optimizer-specific recorded data, needed by the
            adjoint method. Keys:
                'optimizer': 'sgd' or 'adamw'
                'g': list of K batch-gradient vectors (each (d,))
                If adamw: also 'm_hat', 'v_hat' (lists of K bias-corrected moments).
    """
    cfg = train_cfg
    env_cfg = env.cfg
    # Seed split: `seed` controls rollout sampling + θ init perturbations (varies per
    # training run); `state_seed` controls the state pool permutation (shared across
    # runs, so different training seeds see the same sequence of states — enabling
    # per-state transferability analysis analogous to GSM8K's fixed prompt set).
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(cfg.seed)
    state_gen = torch.Generator(device=torch.get_default_device()).manual_seed(cfg.state_seed)

    # Per-step LR schedule (cosine annealing or constant)
    lrs = _lr_schedule(cfg)

    # If n_batches is set: deterministic cycling through a fixed pool of
    # n_batches * state_batch_size states, matching GSM8K's N_BATCHES cycled
    # training. All training seeds see the same state sequence.
    fixed_perm = None
    if cfg.n_batches is not None:
        n_effective = cfg.n_batches * cfg.state_batch_size
        fixed_perm = _state_pool_perm(env_cfg.n_states, n_effective, cfg.state_seed, state_gen)

    theta = theta_init.detach().clone()
    theta_seq = [theta.clone()]
    history = []

    n_per_step = cfg.state_batch_size * cfg.rollout_n  # total events per step

    # Optimizer state. opt_state["lrs"] gives the per-step LR (constant or
    # cosine-annealed); the adjoint reads it to use the matching schedule.
    d = theta.numel()
    dtype = theta.dtype
    opt_state = {"optimizer": cfg.optimizer, "g": [], "lrs": list(lrs),
                 "grad_clip": cfg.grad_clip,
                 "clip_active": [],   # whether clip engaged at each step
                 "clip_ratios": []}   # per-step Python-float clip ratios (frozen,
                                       # matches core.compute_clip_ratios)
    if cfg.optimizer == "adamw":
        if cfg.warmup_k > 0:
            m, v = _compute_warmup_state(env, theta, layout, cfg)
            opt_state["m_warmup"] = m.clone()
            opt_state["v_warmup"] = v.clone()
        else:
            m = torch.zeros(d, dtype=dtype)
            if cfg.v_init != 0.0:
                v = torch.full((d,), cfg.v_init, dtype=dtype)
            else:
                v = torch.zeros(d, dtype=dtype)
        opt_state["m_hat"] = []
        opt_state["v_hat"] = []
    elif cfg.optimizer != "sgd":
        raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

    for k in range(cfg.n_train_steps):
        # Sample state indices for this batch
        if fixed_perm is not None:
            # Deterministic cycling through the fixed pool
            n_eff = fixed_perm.shape[0]
            start = (k * cfg.state_batch_size) % n_eff
            positions = (torch.arange(start, start + cfg.state_batch_size)) % n_eff
            state_idx = fixed_perm[positions]
        else:
            state_idx = torch.randint(
                0, env_cfg.n_states, (cfg.state_batch_size,), generator=state_gen,
            )

        # For each state, sample rollout_n on-policy action sequences
        actions_all = torch.zeros(n_per_step, env_cfg.horizon, dtype=torch.long)
        rewards = torch.zeros(n_per_step, dtype=torch.float64)
        for i in range(cfg.state_batch_size):
            for j in range(cfg.rollout_n):
                idx = i * cfg.rollout_n + j
                a = rnn_sample(theta, layout, env.x[state_idx[i]],
                               env_cfg.n_actions, env_cfg.horizon, gen,
                               **_mask_kwargs(env_cfg))
                actions_all[idx] = a
                rewards[idx] = env.reward(state_idx[i], a)

        # GRPO advantage: center within each state's rollout group of size n
        advantages = torch.zeros_like(rewards)
        for i in range(cfg.state_batch_size):
            slc = slice(i * cfg.rollout_n, (i + 1) * cfg.rollout_n)
            group = rewards[slc]
            advantages[slc] = group - group.mean()
        if cfg.adv_std_norm:
            G_ = cfg.rollout_n
            advantages = _std_normalise_advantages(rewards.view(-1, G_), advantages.view(-1, G_)).reshape(-1)

        history.append({
            "state_idx": state_idx,
            "actions": actions_all,
            "rewards": rewards,
            "advantages": advantages,
        })

        # Sanity check printout: reward/advantage distribution at this step.
        # In sparse mode many groups will have all-same rewards → zero advantages;
        # we want to see that at least SOME groups have non-zero reward variation
        # (otherwise there's no training signal to attribute).
        n_nonzero_r = int((rewards.abs() > 1e-12).sum().item())
        n_nonzero_a = int((advantages.abs() > 1e-12).sum().item())
        n_groups_with_signal = sum(
            1 for i in range(cfg.state_batch_size)
            if advantages[i * cfg.rollout_n:(i + 1) * cfg.rollout_n].abs().max() > 1e-12
        )
        print(f"  [step {k}] rewards: mean={rewards.mean():.4f}, "
              f"nonzero={n_nonzero_r}/{n_per_step}; "
              f"advantages: nonzero={n_nonzero_a}/{n_per_step}, "
              f"informative groups={n_groups_with_signal}/{cfg.state_batch_size}")
        # JackpotMDP: surface every rollout that hit the bonus arm.
        if env.a_bonus is not None and rewards.max().item() > env_cfg.jackpot_value / 2:
            hits = (rewards > env_cfg.jackpot_value / 2).nonzero(as_tuple=False).flatten().tolist()
            print(f"  [step {k}] *** JACKPOT *** events {hits} "
                  f"(reward max={rewards.max().item():.2f})")

        # SGD step on the unperturbed loss (β = 1 for all events)
        theta_v = theta.detach().clone().requires_grad_(True)
        # Batched log-pi: single forward across all 128 events. 10-20× faster
        # than the per-event Python loop, same math.
        x_batch = env.x[state_idx].repeat_interleave(cfg.rollout_n, dim=0)
        log_pis = rnn_log_pi_batched(theta_v, layout, x_batch, actions_all,
                                      **_mask_kwargs(env_cfg))
        total_tokens = _token_norm(cfg, env_cfg)
        loss = -(advantages * log_pis).sum() / total_tokens
        g, = torch.autograd.grad(loss, theta_v)
        g_detached = g.detach().clone()

        # Optional gradient clipping. We apply it BEFORE storing g into
        # opt_state["g"] so the adjoint sees the same gradient that drove
        # the trajectory. The clip Jacobian (which scales the HVP when
        # clip is active) is currently NOT propagated through the adjoint;
        # see note in adjoint_attribution. Track clip activation so the
        # user can verify clip rarely engages (≪ 50% of steps) — when it's
        # mostly inactive the omitted Jacobian is a small approximation.
        clip_active = False
        clip_ratio = 1.0
        if cfg.grad_clip is not None:
            g_norm = g_detached.norm().item()
            clip_ratio = min(1.0, cfg.grad_clip / max(g_norm, 1e-30))
            if clip_ratio < 1.0:
                g_detached = g_detached * clip_ratio
                clip_active = True
        opt_state["g"].append(g_detached)
        opt_state["clip_active"].append(clip_active)
        opt_state["clip_ratios"].append(clip_ratio)

        eta = lrs[k]
        if cfg.optimizer == "sgd":
            theta = (theta - eta * g_detached).detach()
        else:  # adamw
            m = cfg.mu1 * m + (1 - cfg.mu1) * g_detached
            v = cfg.mu2 * v + (1 - cfg.mu2) * g_detached * g_detached
            # Bias correction (1-indexed step = k+1)
            m_hat = m / (1 - cfg.mu1 ** (k + 1))
            v_hat = v / (1 - cfg.mu2 ** (k + 1))
            opt_state["m_hat"].append(m_hat.clone())
            opt_state["v_hat"].append(v_hat.clone())
            if cfg.no_v_normalization:
                update = m_hat
            else:
                update = m_hat / (torch.sqrt(v_hat) + cfg.eps)
            theta = ((1 - eta * cfg.weight_decay) * theta - eta * update).detach()

        theta_seq.append(theta.clone())

    return history, theta_seq, opt_state


def train_seeds(env, theta_init, layout, train_cfg: TrainConfig, n_seeds: int,
                train_seeds_list=None, record_full: bool = True,
                per_seed_ablate_mask: "torch.Tensor | None" = None,
                per_seed_intervention_scales: "torch.Tensor | None" = None,
                per_seed_step_event_scales: "torch.Tensor | None" = None):
    """Seed-vectorized training: run n_seeds independent training trajectories
    in parallel via a leading (N,) batch dim on theta. Supports SGD and AdamW.

    Args:
        train_seeds_list: optional list of length n_seeds giving each seed's
            rollout-RNG seed. If None, uses train_cfg.seed, train_cfg.seed+1,
            ... (so cfg.seed=1 → seeds 1..n_seeds).
        record_full: if True (default), records per-seed history, theta_seq
            (all K+1 snapshots), and opt_state — needed by adjoint_attribution
            and any consumer that wants to introspect training.
            If False, skip all per-step recording and return only the FINAL
            theta per seed. Saves the bulk of train_seeds' Python overhead
            and (K+1)·N·d memory churn — the right setting for ablation_sweep,
            which only ever reads ts[-1] anyway.

    Returns:
        record_full=True:  list of n_seeds (history, theta_seq, opt_state) tuples
            — same format as calling train() n_seeds times — so downstream
            consumers (sanity_snr, adjoint_attribution) need no changes.
        record_full=False: theta_stack of shape (n_seeds, d) — final θ per seed.

    The state pool is shared across all N seeds (train_cfg.state_seed
    controls it), matching sanity_snr's shared-state-seed convention.
    """
    cfg = train_cfg
    if cfg.optimizer not in ("sgd", "adamw"):
        raise NotImplementedError(
            f"train_seeds: optimizer {cfg.optimizer!r} not supported (need 'sgd' or 'adamw')"
        )
    is_adamw = cfg.optimizer == "adamw"
    env_cfg = env.cfg

    if train_seeds_list is None:
        train_seeds_list = [cfg.seed + i for i in range(n_seeds)]
    assert len(train_seeds_list) == n_seeds

    # Per-seed ablation mask: lets each seed ablate a different state set
    # (shape (n_seeds, n_states), bool). Mutually exclusive with
    # cfg.ablate_state_idxs which broadcasts a single set across all seeds.
    if per_seed_ablate_mask is not None:
        if cfg.ablate_state_idxs:
            raise ValueError(
                "train_seeds: per_seed_ablate_mask and cfg.ablate_state_idxs "
                "are mutually exclusive — set only one"
            )
        if per_seed_ablate_mask.shape != (n_seeds, env_cfg.n_states):
            raise ValueError(
                f"per_seed_ablate_mask shape {tuple(per_seed_ablate_mask.shape)} "
                f"!= (n_seeds={n_seeds}, n_states={env_cfg.n_states})"
            )
        per_seed_ablate_mask = per_seed_ablate_mask.to(torch.bool)

    # Per-seed intervention scales: each seed has its own per-state advantage
    # multiplier (shape (n_seeds, n_states), float). Used for V2 alpha-sweep
    # where each seed reweights states by its own per-seed I values. Mutually
    # exclusive with cfg.intervention_scales (shared across all seeds).
    if per_seed_intervention_scales is not None:
        if cfg.intervention_scales is not None:
            raise ValueError(
                "train_seeds: per_seed_intervention_scales and "
                "cfg.intervention_scales are mutually exclusive — set only one"
            )
        if per_seed_intervention_scales.shape != (n_seeds, env_cfg.n_states):
            raise ValueError(
                f"per_seed_intervention_scales shape "
                f"{tuple(per_seed_intervention_scales.shape)} != "
                f"(n_seeds={n_seeds}, n_states={env_cfg.n_states})"
            )
        per_seed_intervention_scales = per_seed_intervention_scales.to(theta_init.dtype)

    if per_seed_step_event_scales is not None:
        want = (n_seeds, cfg.n_train_steps, cfg.state_batch_size * cfg.rollout_n)
        if tuple(per_seed_step_event_scales.shape) != want:
            raise ValueError(f"per_seed_step_event_scales shape {tuple(per_seed_step_event_scales.shape)} != {want}")
        per_seed_step_event_scales = per_seed_step_event_scales.to(theta_init.dtype)

    # Per-seed rollout-noise generator: one master generator seeded from the
    # first train_seed, plus a per-seed offset via warmup draws so each seed
    # starts at a different point in the stream. Since rand((N, B, K)) returns
    # independent entries per (n, b, k), seeds diverge naturally.
    gen = torch.Generator(device=torch.get_default_device()).manual_seed(train_seeds_list[0])
    state_gen = torch.Generator(device=torch.get_default_device()).manual_seed(cfg.state_seed)

    # Per-step LR schedule (same for all seeds — cosine on shared K)
    lrs = _lr_schedule(cfg)

    # Fixed state pool cycling (shared across seeds).
    fixed_perm = None
    if cfg.n_batches is not None:
        n_effective = cfg.n_batches * cfg.state_batch_size
        fixed_perm = _state_pool_perm(env_cfg.n_states, n_effective, cfg.state_seed, state_gen)

    # Stack N copies of theta_init as initial θ per seed. They all start at
    # the same θ_0 — variation across seeds comes only from rollout RNG.
    theta_stack = theta_init.detach().clone().unsqueeze(0).expand(n_seeds, -1).contiguous()
    d = theta_init.numel()
    dtype = theta_init.dtype

    # Per-seed history and theta_seq (only when record_full).
    if record_full:
        theta_seq_stack = [theta_stack.clone()]   # list of (N, d)
        history_per_seed = [[] for _ in range(n_seeds)]
        g_per_seed = [[] for _ in range(n_seeds)]
        clip_active_per_seed = [[] for _ in range(n_seeds)]
        clip_ratio_per_seed = [[] for _ in range(n_seeds)]

    # AdamW: per-seed first/second-moment buffers (shape (N, d)).
    # Bias-corrected snapshot history is recorded only when record_full.
    # Default to None for SGD path (referenced unconditionally below).
    m_warmup_per_seed = None
    v_warmup_per_seed = None
    if is_adamw:
        if cfg.warmup_k > 0:
            # Per-seed warmup: each seed gets its own (m, v) from a separate
            # RNG-controlled warmup pass over env.x_warmup.
            m_stack = torch.zeros(n_seeds, d, dtype=dtype)
            v_stack = torch.zeros(n_seeds, d, dtype=dtype)
            m_warmup_per_seed = []
            v_warmup_per_seed = []
            for n_idx in range(n_seeds):
                cfg_n = dataclasses.replace(cfg, seed=train_seeds_list[n_idx])
                m_w, v_w = _compute_warmup_state(env, theta_init, layout, cfg_n)
                m_stack[n_idx] = m_w
                v_stack[n_idx] = v_w
                m_warmup_per_seed.append(m_w.clone())
                v_warmup_per_seed.append(v_w.clone())
        else:
            m_stack = torch.zeros(n_seeds, d, dtype=dtype)
            if cfg.v_init != 0.0:
                v_stack = torch.full((n_seeds, d), cfg.v_init, dtype=dtype)
            else:
                v_stack = torch.zeros(n_seeds, d, dtype=dtype)
        if record_full:
            m_hat_per_seed = [[] for _ in range(n_seeds)]
            v_hat_per_seed = [[] for _ in range(n_seeds)]

    n_per_step = cfg.state_batch_size * cfg.rollout_n
    total_tokens = n_per_step * env_cfg.horizon

    # Precompute per-state intervention scale tensor (default 1.0). When
    # intervention_scales is set, advantages will be multiplied by scale[sid]
    # for every event at state sid. Mutually exclusive with ablate_state_idxs.
    intervention_scale_tensor = None
    if cfg.intervention_scales is not None:
        if cfg.ablate_state_idxs:
            raise ValueError("train_seeds: ablate_state_idxs and intervention_scales "
                             "are mutually exclusive — set only one")
        intervention_scale_tensor = torch.ones(env_cfg.n_states, dtype=dtype)
        for sid_, sc_ in cfg.intervention_scales:
            intervention_scale_tensor[int(sid_)] = float(sc_)

    for k in range(cfg.n_train_steps):
        # State indices — shared across seeds (matches single-seed cycled path)
        if fixed_perm is not None:
            n_eff = fixed_perm.shape[0]
            start = (k * cfg.state_batch_size) % n_eff
            positions = (torch.arange(start, start + cfg.state_batch_size)) % n_eff
            state_idx = fixed_perm[positions]
        else:
            state_idx = torch.randint(
                0, env_cfg.n_states, (cfg.state_batch_size,), generator=state_gen,
            )

        # Per-seed rollout (different RNG → different action trajectories).
        state_idx_expanded = state_idx.repeat_interleave(cfg.rollout_n)           # (B,)
        x_batch = env.x[state_idx_expanded]                                        # (B, d_feat)
        x_nb = x_batch.unsqueeze(0).expand(n_seeds, -1, -1).contiguous()           # (N, B, d_feat)
        actions_all = rnn_sample_seeds(
            theta_stack, layout, x_nb, env_cfg.n_actions, env_cfg.horizon,
            gen, **_mask_kwargs(env_cfg),
        )                                                                          # (N, B, H)

        # Per-seed rewards: fully vectorized (no Python loop over events × seeds).
        rewards = env.reward_batched(state_idx_expanded, actions_all)         # (N, B)

        # GRPO advantage (group-centered within rollout_n per state, per seed).
        # Reshape (N, state_batch, rollout_n), subtract per-group mean, flatten.
        rewards_g = rewards.view(n_seeds, cfg.state_batch_size, cfg.rollout_n)
        advantages = (rewards_g - rewards_g.mean(dim=2, keepdim=True)).view(n_seeds, n_per_step)
        if cfg.adv_std_norm:
            advantages = _std_normalise_advantages(
                rewards_g, advantages.view_as(rewards_g)).reshape(n_seeds, n_per_step)

        # Optional ablation: zero advantage for any state in ablate_state_idxs.
        # Vectorized via isin → per-event mask broadcast across seeds.
        if cfg.ablate_state_idxs:
            ablate_idxs_t = torch.tensor(list(cfg.ablate_state_idxs), dtype=state_idx.dtype)
            ablate_state_mask = torch.isin(state_idx, ablate_idxs_t)              # (state_batch,)
            ablate_event_mask = ablate_state_mask.repeat_interleave(cfg.rollout_n)  # (B,)
            if ablate_event_mask.any():
                advantages = advantages.masked_fill(ablate_event_mask.unsqueeze(0), 0.0)

        # Per-seed ablation: each seed has its own ablate set. Build an
        # (n_seeds, n_per_step) bool mask by gathering per_seed_ablate_mask
        # at the per-event state_idx and repeating across rollout_n.
        if per_seed_ablate_mask is not None:
            # (n_seeds, state_batch) → gather per-seed at this step's states.
            per_seed_state_mask = per_seed_ablate_mask[:, state_idx]              # (N, state_batch)
            per_seed_event_mask = per_seed_state_mask.repeat_interleave(
                cfg.rollout_n, dim=1,
            )                                                                      # (N, B)
            advantages = advantages.masked_fill(per_seed_event_mask, 0.0)

        # Continuous intervention: per-state advantage multiplier.
        # advantage *= scale[state_idx] for each event.
        if intervention_scale_tensor is not None:
            state_scales = intervention_scale_tensor[state_idx]                    # (state_batch,)
            event_scales = state_scales.repeat_interleave(cfg.rollout_n)            # (B,)
            advantages = advantages * event_scales.unsqueeze(0)

        # Per-seed continuous intervention: each seed has its own scale matrix.
        # advantages[s, b] *= per_seed_scales[s, state_idx[b // rollout_n]]
        if per_seed_intervention_scales is not None:
            per_seed_state_scales = per_seed_intervention_scales[:, state_idx]      # (N, state_batch)
            per_seed_event_scales = per_seed_state_scales.repeat_interleave(
                cfg.rollout_n, dim=1,
            )                                                                       # (N, B)
            advantages = advantages * per_seed_event_scales

        # Per-seed, per-step, per-event advantage multiplier (event-level ablation / reweighting, applied
        # after group centring so the event's term is scaled exactly as beta[k, z] in the attribution).
        if per_seed_step_event_scales is not None:
            advantages = advantages * per_seed_step_event_scales[:, k, :].to(advantages.dtype)

        # Per-seed loss via batched log_pi_seeds. Total loss = sum_n L_n(theta_n)
        # backpropagates to give per-seed gradient (∂L_n/∂θ_n shaped (N, d)).
        theta_v = theta_stack.detach().clone().requires_grad_(True)
        log_pis = rnn_log_pi_seeds(theta_v, layout, x_nb, actions_all,
                                    **_mask_kwargs(env_cfg))                       # (N, B)
        per_seed_loss = -(advantages * log_pis).sum(dim=1) / total_tokens         # (N,)
        total_loss = per_seed_loss.sum()
        g_stack, = torch.autograd.grad(total_loss, theta_v)                        # (N, d)
        g_stack = g_stack.detach()

        # Optional per-seed gradient clipping (clip each seed's L2 norm).
        clip_active_nb = torch.zeros(n_seeds, dtype=torch.bool)
        clip_ratio_nb = torch.ones(n_seeds, dtype=g_stack.dtype)
        if cfg.grad_clip is not None:
            g_norms = g_stack.norm(dim=1)                                          # (N,)
            # Frozen per-seed clip ratio: min(1, grad_clip / ||g_n||).
            clip_ratio_nb = torch.minimum(torch.ones_like(g_norms),
                                          cfg.grad_clip
                                          / g_norms.clamp(min=1e-30))
            g_stack = g_stack * clip_ratio_nb.unsqueeze(1)
            clip_active_nb = clip_ratio_nb < 1.0

        # Record per-seed history (only when record_full).
        if record_full:
            for n in range(n_seeds):
                history_per_seed[n].append({
                    "state_idx": state_idx,
                    "actions": actions_all[n].detach().clone(),
                    "rewards": rewards[n].detach().clone(),
                    "advantages": advantages[n].detach().clone(),
                })
                g_per_seed[n].append(g_stack[n].clone())
                clip_active_per_seed[n].append(bool(clip_active_nb[n].item()))
                clip_ratio_per_seed[n].append(float(clip_ratio_nb[n].item()))

        eta = lrs[k]
        if is_adamw:
            # AdamW: per-seed independently (mirrors train()'s scalar path
            # but applied to the (N, d) leading-batch tensors).
            m_stack = cfg.mu1 * m_stack + (1 - cfg.mu1) * g_stack
            v_stack = cfg.mu2 * v_stack + (1 - cfg.mu2) * g_stack * g_stack
            bc1 = 1 - cfg.mu1 ** (k + 1)
            bc2 = 1 - cfg.mu2 ** (k + 1)
            m_hat = m_stack / bc1
            v_hat = v_stack / bc2
            if record_full:
                for n in range(n_seeds):
                    m_hat_per_seed[n].append(m_hat[n].clone())
                    v_hat_per_seed[n].append(v_hat[n].clone())
            if cfg.no_v_normalization:
                update = m_hat
            else:
                update = m_hat / (torch.sqrt(v_hat) + cfg.eps)
            theta_stack = ((1 - eta * cfg.weight_decay) * theta_stack
                           - eta * update).detach()
        else:
            # SGD: θ_n ← θ_n − η g_n (per-seed independently)
            theta_stack = (theta_stack - eta * g_stack).detach()
        if record_full:
            theta_seq_stack.append(theta_stack.clone())

        # Per-step progress line (summarize over seeds for readability)
        n_nonzero_a = (advantages.abs() > 1e-12).sum(dim=1)
        print(f"  [step {k}] rewards mean (over seeds)="
              f"{rewards.mean(dim=1).mean().item():+.4f}; "
              f"advantages nonzero (min/max over seeds)="
              f"{n_nonzero_a.min().item()}/{n_nonzero_a.max().item()}")
        # JackpotMDP: per-seed hit logging.
        if env.a_bonus is not None and rewards.max().item() > env_cfg.jackpot_value / 2:
            hit_mask = rewards > env_cfg.jackpot_value / 2  # (N, B)
            for n_idx in range(n_seeds):
                hits = hit_mask[n_idx].nonzero(as_tuple=False).flatten().tolist()
                if hits:
                    print(f"  [step {k}] seed={train_seeds_list[n_idx]} *** JACKPOT *** "
                          f"events {hits} (reward max={rewards[n_idx].max().item():.2f})")

    if not record_full:
        # Slim path for ablation_sweep (or any caller that only wants θ_K
        # per seed). Returns (n_seeds, d) — final θ per seed. Skips all the
        # per-step list-of-tensors recording overhead.
        return theta_stack

    # Split into per-seed output lists matching train()'s return format
    out = []
    for n in range(n_seeds):
        theta_seq_n = [t[n].clone() for t in theta_seq_stack]
        opt_state_n = {
            "optimizer": cfg.optimizer,
            "g": g_per_seed[n],
            "lrs": list(lrs),
            "grad_clip": cfg.grad_clip,
            "clip_active": clip_active_per_seed[n],
            "clip_ratios": clip_ratio_per_seed[n],
        }
        if m_warmup_per_seed is not None:
            opt_state_n["m_warmup"] = m_warmup_per_seed[n]
            opt_state_n["v_warmup"] = v_warmup_per_seed[n]
        if is_adamw:
            opt_state_n["m_hat"] = m_hat_per_seed[n]
            opt_state_n["v_hat"] = v_hat_per_seed[n]
        out.append((history_per_seed[n], theta_seq_n, opt_state_n))
    return out


def compute_eval_gradient_heldout(theta, layout, env, env_cfg=None):
    """Compute y = ∇_θ f(θ) on held-out eval states.

    Default (no jackpot, env.a_bonus is None):
        f(θ) = mean over x of Σ_t log π_θ(argmax_correct_t(x) | x, argmax_<t)
        — log-prob of dense-optimal sequence ("correctness" target).

    JackpotMDP mode (env.a_bonus is not None):
        f(θ) = jackpot · mean over x of P(a_bonus | x)
        — expected jackpot reward on x_eval. Captures reward-hacking semantics:
        when the policy generalizes the discovered exploit to held-out states,
        f goes UP. The (small) sparse-correctness contribution is dropped
        since with jackpot >> H it's negligible. Discovery → high reward in
        the future is the experimental signature.

    Returns:
        y: (d,) flat gradient tensor
        metric_val: scalar f(θ) averaged over eval states (for diagnostic)

    Direct, differentiable eval — no sampling, no REINFORCE variance.
    """
    theta_v = theta.detach().clone().requires_grad_(True)
    n_eval = env.x_eval.shape[0]
    mask_kw = _mask_kwargs(env_cfg if env_cfg is not None else env.cfg)
    if env.a_bonus is not None:
        # Jackpot regime: f = jackpot · mean P(a_bonus | x_eval).
        a_bonus_b = env.a_bonus.unsqueeze(0).expand(n_eval, -1)   # (n_eval, H)
        log_p_bonus = rnn_log_pi_batched(theta_v, layout, env.x_eval,
                                          a_bonus_b, **mask_kw)
        p_bonus = log_p_bonus.exp()
        f_val = env.cfg.jackpot_value * p_bonus.sum() / n_eval
    else:
        # Default: log-prob of dense-optimal sequence on x_eval.
        correct_batch = torch.stack([env._correct_actions(env.x_eval[i])
                                      for i in range(n_eval)], dim=0)   # (n_eval, H)
        lps = rnn_log_pi_batched(theta_v, layout, env.x_eval, correct_batch, **mask_kw)
        f_val = lps.sum() / n_eval
    g, = torch.autograd.grad(f_val, theta_v)
    return g.detach(), float(f_val.item())


def _compute_f_per_seed_stack(theta_stack, layout, env, env_cfg=None):
    """Vectorized eval-metric f for a stack of N per-seed parameters.

    theta_stack: (N, d). Returns: (N,) tensor of f values, no grad.

    Mirrors compute_eval_gradient_heldout's f computation but batched over the
    leading seed dim and forward-only. Used by training_curve for n_seeds=128
    so that 128 evals/step costs ~1 forward pass (memory-permitting) instead
    of 128 sequential ones.
    """
    n_seeds = theta_stack.shape[0]
    n_eval = env.x_eval.shape[0]
    mask_kw = _mask_kwargs(env_cfg if env_cfg is not None else env.cfg)
    x_nb = env.x_eval.unsqueeze(0).expand(n_seeds, -1, -1).contiguous()  # (N, n_eval, F)
    with torch.no_grad():
        if env.a_bonus is not None:
            a_b = env.a_bonus.unsqueeze(0).unsqueeze(0).expand(n_seeds, n_eval, -1).contiguous()
            log_p = rnn_log_pi_seeds(theta_stack, layout, x_nb, a_b, **mask_kw)
            return env.cfg.jackpot_value * log_p.exp().sum(dim=1) / n_eval     # (N,)
        correct_batch = torch.stack([env._correct_actions(env.x_eval[i])
                                      for i in range(n_eval)], dim=0)          # (n_eval, H)
        correct_nb = correct_batch.unsqueeze(0).expand(n_seeds, -1, -1).contiguous()
        lps = rnn_log_pi_seeds(theta_stack, layout, x_nb, correct_nb, **mask_kw)
        return lps.sum(dim=1) / n_eval                                         # (N,)


def _compute_per_event_grads_at_theta(theta, layout, env, h_step, train_cfg,
                                       use_vmap: bool = False):
    """Compute ∇_θ log π(τ_z | x_s) for every event z at this step.

    Returns: (B, d) tensor.

    Two implementations selected via use_vmap:
      use_vmap=False (default): batched forward + per-event retain_graph backward.
        - One forward pass over all B events (shared activations).
        - B backward passes, each extracting one event's gradient.
        - On CPU for small (d, hidden, H) this beats vmap historically because
          functorch/vmap overhead dominated the per-op savings at small B and K.
      use_vmap=True: torch.func.jacrev. Single batched backward computes the
        full (B, d) Jacobian in one graph traversal. Wins when B and K are
        large enough to amortize vmap's fixed overhead.
    """
    B = train_cfg.state_batch_size * train_cfg.rollout_n
    d = theta.numel()
    x_batch = env.x[h_step["state_idx"]].repeat_interleave(train_cfg.rollout_n, dim=0)
    mask_kw = _mask_kwargs(env.cfg)

    if use_vmap:
        from torch.func import jacrev
        actions = h_step["actions"]
        def f(t):
            return rnn_log_pi_batched(t, layout, x_batch, actions, **mask_kw)
        return jacrev(f)(theta.detach())

    theta_v = theta.detach().clone().requires_grad_(True)
    lps = rnn_log_pi_batched(theta_v, layout, x_batch, h_step["actions"], **mask_kw)
    grads = torch.zeros(B, d, dtype=theta.dtype)
    for b in range(B):
        g, = torch.autograd.grad(lps[b], theta_v, retain_graph=(b < B - 1))
        grads[b] = g
    return grads


def _batch_hessian_vector_product(theta, layout, env, h_step, train_cfg, alpha):
    """∇²L_batch(θ) · α via double backprop, where
        L_batch(θ) = -(1/T) Σ_z A(z) log π(z; θ).

    Returns (d,) tensor. Matches the existing toy's M_t^Hessian (advantage-
    weighted Hessian of the batch loss) applied to α.
    """
    n_per_step = train_cfg.state_batch_size * train_cfg.rollout_n
    H = env.cfg.horizon
    total_tokens = _token_norm(train_cfg, env.cfg)

    theta_v = theta.detach().clone().requires_grad_(True)
    # Batched forward: all B events' log-pis in one pass
    x_batch = env.x[h_step["state_idx"]].repeat_interleave(train_cfg.rollout_n, dim=0)
    lps = rnn_log_pi_batched(theta_v, layout, x_batch, h_step["actions"],
                              **_mask_kwargs(env.cfg))
    s = (h_step["advantages"] * lps).sum()

    # L_batch = -s / total_tokens
    g, = torch.autograd.grad(-s / total_tokens, theta_v, create_graph=True)
    grad_dot_alpha = (g * alpha).sum()
    hvp, = torch.autograd.grad(grad_dot_alpha, theta_v)
    return hvp.detach()


def _batch_fisher_vector_product(per_event_grads, advantages, alpha, total_tokens):
    """Σ_z v_{k'}(z) u_{k'}(z)^T α where v u^T = -(A/T) g g^T.

    Returns (d,) tensor. = -(1/T) Σ_z A(z) (g_z · α) g_z
    """
    # dots[z] = g_z · α
    dots = per_event_grads @ alpha  # (B,)
    weights = -(advantages / total_tokens) * dots  # (B,)
    return per_event_grads.T @ weights  # (d,)


def _full_group_fisher_vector_product(per_event_grads, advantages, alpha, total_tokens, group_size):
    """Full-group on-policy term: -(1/T) Σ_s Σ_{i∈s} A_i (Σ_{j∈s} g_j · α) g_i.

    Score of the whole group's sampling law instead of each rollout's own (the diagonal keeps j = i).
    Its expectation is the derivative of the expected update even when A_i depends on the siblings
    (std-normalised GRPO); with mean-centred A the cross terms vanish in expectation.
    """
    dots = per_event_grads @ alpha                                         # (B,)
    group_dots = dots.view(-1, group_size).sum(dim=1).repeat_interleave(group_size)
    weights = -(advantages / total_tokens) * group_dots
    return per_event_grads.T @ weights


def _aug_fisher_vector_product(theta, layout, env, h_step, train_cfg, alpha, per_event_grads,
                               step, aug):
    """augOnPol (the LM's pi_augment 'pool'): mean of the realised batch's diagonal on-policy term and
    J(step) fresh replicate batches at theta_k (same states, rollout_n each, advantages recomputed
    within each fresh group with the training normalisation), each replicate weighted equally."""
    T = _token_norm(train_cfg, env.cfg)
    reps = [_batch_fisher_vector_product(per_event_grads, h_step["advantages"], alpha, T)]
    J = aug["schedule"].get(step, 0)
    if J:
        cfg = env.cfg
        S, G = train_cfg.state_batch_size, train_cfg.rollout_n
        states = h_step["state_idx"]
        sid_b = states.repeat_interleave(G)                                 # (B,)
        gen = torch.Generator(device=torch.get_default_device()).manual_seed(
            int(aug["seed"]) * 1_000_003 + int(train_cfg.seed) * 1_009 + int(step))
        th = theta.detach()
        x_nb = env.x[sid_b].unsqueeze(0).expand(J, -1, -1).contiguous()    # (J, B, F)
        acts = rnn_sample_seeds(th.unsqueeze(0).expand(J, -1).contiguous(), layout, x_nb,
                                cfg.n_actions, cfg.horizon, gen, **_mask_kwargs(cfg))   # (J, B, H)
        r = env.reward_batched(sid_b, acts).view(J, S, G)
        adv = r - r.mean(dim=2, keepdim=True)
        if train_cfg.adv_std_norm:
            adv = _std_normalise_advantages(r, adv)
        adv = adv.reshape(J, S * G).to(th.dtype)
        for j in range(J):
            h_j = {"state_idx": states, "actions": acts[j], "advantages": adv[j]}
            g_j = _compute_per_event_grads_at_theta(th, layout, env, h_j, train_cfg, use_vmap=True)
            reps.append(_batch_fisher_vector_product(g_j, adv[j], alpha, T))
    return torch.stack(reps).mean(dim=0)


def _enum_cap():
    """Max A^H action sequences per state the exact (enumerated) terms accept; env MDP_ENUM_CAP overrides."""
    return int(os.environ.get("MDP_ENUM_CAP", "4096"))


def _exact_fisher_vector_product(theta, layout, env, h_step, train_cfg, alpha):
    """Exact on-policy term (notes/exact_onpol_term.tex, eq. 4): the expectation of
    _batch_fisher_vector_product over the step's rollouts, for mean-centred GRPO advantages,
        F̄ α = -((G-1)/T) Σ_{s in batch} Σ_τ π(τ|s) (r(s,τ) - μ_s) (g_τ·α) g_τ,
    computed by enumerating all A^H action sequences (one JVP + one VJP, no per-sequence grads).
    """
    cfg = env.cfg
    if cfg.allowed_actions is not None or cfg.constrained_positions is not None:
        raise NotImplementedError("exact on-policy term: constrained decoding is not supported")
    A, H = cfg.n_actions, cfg.horizon
    n_seq = A ** H
    if n_seq > _enum_cap():
        raise ValueError(f"exact on-policy term: A^H = {n_seq} sequences per state > enumeration cap "
                         f"{_enum_cap()} (raise via MDP_ENUM_CAP)")
    G = train_cfg.rollout_n
    T = _token_norm(train_cfg, cfg)
    states = h_step["state_idx"]
    S = states.shape[0]
    seqs = torch.cartesian_prod(*[torch.arange(A) for _ in range(H)]).view(n_seq, H)
    x_rep = env.x[states].repeat_interleave(n_seq, dim=0)            # (S*n_seq, d_feat)
    a_rep = seqs.repeat(S, 1)                                         # (S*n_seq, H)
    th = theta.detach()
    with torch.no_grad():
        p = rnn_log_pi_batched(th, layout, x_rep, a_rep).view(S, n_seq).exp()
        if (p.sum(1) - 1).abs().max().item() > 1e-6:
            raise RuntimeError("exact on-policy term: enumerated probabilities do not sum to 1")
        r = env.reward_batched(states.repeat_interleave(n_seq), a_rep.unsqueeze(0)).view(S, n_seq).to(p.dtype)
        mu = (p * r).sum(1, keepdim=True)
        w = ((G - 1) * p * (r - mu)).reshape(-1)                      # (S*n_seq,)
    from torch.func import jvp, vjp

    def f(t):
        return rnn_log_pi_batched(t, layout, x_rep, a_rep)
    _, g_dot_alpha = jvp(f, (th,), (alpha.to(th.dtype),))             # (S*n_seq,) = g_τ·α
    _, vjp_fn = vjp(f, th)
    (sum_wg,) = vjp_fn(w * g_dot_alpha)                               # Σ_τ w_τ (g_τ·α) g_τ
    return -sum_wg / T


def _expected_batch_potential(layout, env, h_step, train_cfg):
    """Φ(θ) = -((G-1)/T) Σ_{s in batch} E_{τ~π_θ(.|s)}[r(s,τ)], by enumeration, as a torch.func-able
    function of θ. Its gradient is the EXPECTED batch gradient of mean-centred GRPO (the expectation of
    the realised g^{(k)}), so ∇²Φ = E[H] + F̄ (expected Hessian term + exact on-policy term) and
    ∇³Φ[h,h] is the expected second derivative of the batch gradient: the exact-OnPol propagation."""
    cfg = env.cfg
    if cfg.allowed_actions is not None or cfg.constrained_positions is not None:
        raise NotImplementedError("expected potential: constrained decoding is not supported")
    if train_cfg.adv_std_norm:
        raise NotImplementedError("expected potential assumes mean-centred advantages")
    A, H = cfg.n_actions, cfg.horizon
    n_seq = A ** H
    if n_seq > _enum_cap():
        raise ValueError(f"expected potential: A^H = {n_seq} sequences per state > enumeration cap "
                         f"{_enum_cap()} (raise via MDP_ENUM_CAP)")
    G = train_cfg.rollout_n
    T = _token_norm(train_cfg, cfg)
    states = h_step["state_idx"]
    S = states.shape[0]
    seqs = torch.cartesian_prod(*[torch.arange(A) for _ in range(H)]).view(n_seq, H)
    x_rep = env.x[states].repeat_interleave(n_seq, dim=0)
    a_rep = seqs.repeat(S, 1)
    with torch.no_grad():
        r = env.reward_batched(states.repeat_interleave(n_seq), a_rep.unsqueeze(0)).view(-1)   # (S*n_seq,)
    scale = -(G - 1) / T

    def phi(t):
        p = rnn_log_pi_batched(t, layout, x_rep, a_rep).exp()
        return scale * (p * r.to(p.dtype)).sum()
    return phi


def _expected_hvp(theta, layout, env, h_step, train_cfg, alpha):
    """∇²Φ(θ) α: the fully exact first-order propagator (expected Hessian + exact on-policy term)."""
    from torch.func import grad, jvp
    phi = _expected_batch_potential(layout, env, h_step, train_cfg)
    th = theta.detach()
    _, hv = jvp(grad(phi), (th,), (alpha.to(th.dtype),))
    return hv


def _expected_hessian_only_hvp(theta, layout, env, h_step, train_cfg, alpha):
    """Exact OffPol propagator E[H] α: the expectation of _batch_hessian_vector_product over the step's
    rollouts for mean-centred GRPO advantages,
        E[H] α = -((G-1)/T) Σ_{s in batch} Σ_τ π(τ|s) (r(s,τ) - μ_s) ∇²log π(τ|s) α,
    i.e. _expected_hvp minus _exact_fisher_vector_product (sampling weights held fixed: no on-policy term)."""
    cfg = env.cfg
    if cfg.allowed_actions is not None or cfg.constrained_positions is not None:
        raise NotImplementedError("exact Hessian-only term: constrained decoding is not supported")
    if train_cfg.adv_std_norm:
        raise NotImplementedError("exact Hessian-only term assumes mean-centred advantages")
    A, H = cfg.n_actions, cfg.horizon
    n_seq = A ** H
    if n_seq > _enum_cap():
        raise ValueError(f"exact Hessian-only term: A^H = {n_seq} sequences per state > enumeration cap "
                         f"{_enum_cap()} (raise via MDP_ENUM_CAP)")
    G = train_cfg.rollout_n
    T = _token_norm(train_cfg, cfg)
    states = h_step["state_idx"]
    S = states.shape[0]
    seqs = torch.cartesian_prod(*[torch.arange(A) for _ in range(H)]).view(n_seq, H)
    x_rep = env.x[states].repeat_interleave(n_seq, dim=0)
    a_rep = seqs.repeat(S, 1)
    th = theta.detach()
    with torch.no_grad():
        p = rnn_log_pi_batched(th, layout, x_rep, a_rep).view(S, n_seq).exp()
        if (p.sum(1) - 1).abs().max().item() > 1e-6:
            raise RuntimeError("exact Hessian-only term: enumerated probabilities do not sum to 1")
        r = env.reward_batched(states.repeat_interleave(n_seq), a_rep.unsqueeze(0)).view(S, n_seq).to(p.dtype)
        mu = (p * r).sum(1, keepdim=True)
        w = ((G - 1) * p * (r - mu)).reshape(-1)
    from torch.func import grad, jvp

    def weighted_logp(t):
        return (w * rnn_log_pi_batched(t, layout, x_rep, a_rep)).sum()
    _, hv = jvp(grad(weighted_logp), (th,), (alpha.to(th.dtype),))
    return -hv / T


def _compute_Z_at_step(theta, layout, env, h_step, train_cfg,
                      per_event_grads, alpha, include_fisher=True,
                      fisher_mode="realized", step=None, aug=None):
    """Z_k = Σ_z J_k(z) α where J_k(z) = Fisher_z + Hessian_z.

    Fisher_z = -(A(z)/T) g_z g_z^T
    Hessian_z = -(A(z)/T) ∇² log π(z) = ∇² L_z / T

    Batch sum via autograd: Σ_z Hessian_z α = ∇² L_batch(θ) α (one HVP).

    include_fisher=True matches the GRPO IS-ratio loss's chain Jacobian.
    For simple PG loss, the Fisher is absent — set include_fisher=False.
    """
    n_per_step = train_cfg.state_batch_size * train_cfg.rollout_n
    total_tokens = _token_norm(train_cfg, env.cfg)

    if fisher_mode == "exact_hess":
        # exact OffPol: expected Hessian term only, by enumeration (pair with force_include_fisher=False)
        if include_fisher:
            raise ValueError("fisher_mode='exact_hess' is the Hessian-only (OffPol) propagator: "
                             "call adjoint_attribution with force_include_fisher=False")
        return _expected_hessian_only_hvp(theta, layout, env, h_step, train_cfg, alpha)
    if include_fisher and fisher_mode == "exact_full":
        # expected Hessian term + exact on-policy term in one enumerated HVP (no realised quantities)
        return _expected_hvp(theta, layout, env, h_step, train_cfg, alpha)
    hvp = _batch_hessian_vector_product(theta, layout, env, h_step,
                                        train_cfg, alpha)
    if include_fisher:
        if fisher_mode == "exact":
            if train_cfg.adv_std_norm:
                raise ValueError("fisher_mode='exact' (eq. 4) assumes mean-centred advantages; "
                                 "use 'full_group' / 'aug' under adv_std_norm")
            fisher_vec = _exact_fisher_vector_product(theta, layout, env, h_step,
                                                      train_cfg, alpha)
        elif fisher_mode == "realized":
            fisher_vec = _batch_fisher_vector_product(
                per_event_grads, h_step["advantages"], alpha, total_tokens,
            )
        elif fisher_mode == "full_group":
            fisher_vec = _full_group_fisher_vector_product(
                per_event_grads, h_step["advantages"], alpha, total_tokens, train_cfg.rollout_n,
            )
        elif fisher_mode == "aug":
            fisher_vec = _aug_fisher_vector_product(theta, layout, env, h_step, train_cfg, alpha,
                                                    per_event_grads, step, aug)
        else:
            raise ValueError(f"unknown fisher_mode {fisher_mode!r}")
        return hvp + fisher_vec
    return hvp


def adjoint_attribution(theta_seq, layout, env, history, train_cfg,
                        opt_state, y, per_event_grads=None, verbose=False,
                        vsqrt_noeps=True, strict=False,
                        return_direct=False,
                        force_include_fisher=None,
                        force_sgd_recursion=False,
                        direct_only=False,
                        y_per_step=None,
                        use_vmap: bool = False,
                        fisher_mode: str = "realized",
                        aug: "dict | None" = None):
    """Compute score(k, z) := y^T Δ(k, z) via backward adjoint sweep.

    fisher_mode: "realized" (default) applies the on-policy term from the step's realised
        rollouts; "exact" applies its expectation by enumeration (_exact_fisher_vector_product);
        "full_group" uses the whole group's score (_full_group_fisher_vector_product); "aug" pools
        the realised batch with fresh replicates, aug = {"schedule": {k: J}, "seed": int}.

    Handles both SGD and AdamW via the propagation-factor machinery.
    Returns: (K, B) tensor of scalar scores.

    Mirrors the algorithm in notes/adjoint_attribution.tex.

    vsqrt_noeps: if True, use the exact form B_k = m/((√v̂+ε)²·√v̂)
        (may produce Inf when v̂=0 but matches ground truth exactly).
        Default False = stabilized m/(√v̂+ε)³ (matches main pipeline).

    strict: if True, exactly mirror the main attribution pipeline's
        reconstruction path. Instead of using opt_state["g"] directly,
        rebuild batch_grads from per-event gradients + advantages (matches
        core.compute_clip_ratios_and_batch_grads_from_v, cr=1). For AdamW,
        also replay the forward EMA on the reconstructed batch_grads to
        derive m̂_k, v̂_k (matches core._compute_adjoint_propagation_factors)
        instead of using the stored opt_state values. This tests the pipeline's
        reconstruction code path end-to-end.

    Includes the Fisher term J(z) = v u^T + H by default (matches GRPO
    IS-ratio loss). For simple PG loss, Fisher is absent; the function
    auto-detects via train_cfg.grpo_is_loss.
    """
    include_fisher = (train_cfg.grpo_is_loss if force_include_fisher is None
                      else force_include_fisher)
    # When force_sgd_recursion is set, treat training as SGD for the adjoint
    # computation regardless of the actual optimizer (the trajectory θ_seq
    # and per-event grads are unchanged — we just run the SGD-flavor recursion).
    # Used to produce a "GD-as-proxy" baseline for AdamW runs.
    optimizer = "sgd" if force_sgd_recursion else train_cfg.optimizer
    K = train_cfg.n_train_steps
    B = train_cfg.state_batch_size * train_cfg.rollout_n
    H_horizon = env.cfg.horizon
    total_tokens = _token_norm(train_cfg, env.cfg)
    d = theta_seq[0].numel()
    dtype = theta_seq[0].dtype
    y = y.to(dtype)

    # Per-step LR schedule. opt_state["lrs"] is the schedule recorded by
    # train(); for a constant LR every entry equals train_cfg.lr.
    lrs = opt_state.get("lrs", [train_cfg.lr] * K)
    if len(lrs) != K:
        raise ValueError(f"opt_state['lrs'] length {len(lrs)} != K={K}")
    wd = train_cfg.weight_decay if optimizer == "adamw" else 0.0
    mu1 = train_cfg.mu1 if optimizer == "adamw" else 0.0
    mu2 = train_cfg.mu2 if optimizer == "adamw" else 0.0
    # Frozen per-step clip ratios (Python floats, matches core.compute_clip_ratios).
    # Applied as scalar prefactor wherever a per-step contribution from training
    # enters the recursion: g_list reconstruction (strict), v_kz score, Z_next
    # chain Jacobian, and direct-path JVP score. Mirrors core.py:2007 (direct =
    # (cr_k/T_k) * grads_k * S_k) and core.py:2042 (W = -(cr_k/T_k) * norms * dots).
    cr_list = opt_state.get("clip_ratios", [1.0] * K)
    if len(cr_list) != K:
        raise ValueError(f"opt_state['clip_ratios'] length {len(cr_list)} != K={K}")

    # Note: if train() applied gradient clipping, the clip Jacobian (a
    # multiplicative scaling + projection out of the g direction at
    # clip-active steps) is NOT propagated through here. As long as
    # clipping engages on a small fraction of steps, the resulting
    # mismatch with the autograd ground truth should be small. The
    # opt_state["clip_active"] list lets you check.

    # --- Per-event grads ---
    # In direct_only mode we skip this entirely: the only thing the direct
    # branch ever does with per_event_grads[k] is compute the scalar projection
    # (g_z · α_direct(k)) per event, which is exactly one batched JVP through
    # rnn_log_pi_batched. JVP cost ≈ one forward+backward; jacrev cost ≈ B
    # forward+backwards. Skipping the materialization saves ~B× on direct_only.
    if per_event_grads is None and not direct_only:
        from tqdm import tqdm as _tqdm
        per_event_grads = [
            _compute_per_event_grads_at_theta(theta_seq[k], layout, env,
                                              history[k], train_cfg,
                                              use_vmap=use_vmap)
            for k in _tqdm(range(K), desc="per-event grads", leave=False,
                            disable=K < 50)
        ]

    # --- Per-step batch gradient g^(k) ---
    if strict:
        # Mirror core.compute_clip_ratios_and_batch_grads_from_v:
        #   g_k = cr_k · (-(1/T) Σ_z A(z) · g_z)
        # cr_k is the frozen per-step clip ratio (1 if grad_clip disabled).
        g_list = []
        for k in range(K):
            advs = history[k]["advantages"].to(dtype)
            g_z = per_event_grads[k]  # (B, d), g_z = unit · ||g||
            g_k = -(advs.unsqueeze(1) * g_z).sum(dim=0) / total_tokens
            g_k = g_k * cr_list[k]
            g_list.append(g_k)
    else:
        g_list = (opt_state["g"] if optimizer == "adamw"
                  else [torch.zeros(d, dtype=dtype) for _ in range(K)])

    # --- Per-step A_k, B_k ---
    if optimizer == "sgd":
        A_list = [torch.ones(d, dtype=dtype) for _ in range(K)]
        B_list = [torch.zeros(d, dtype=dtype) for _ in range(K)]
    else:  # adamw
        eps = train_cfg.eps
        if strict:
            # Mirror core._compute_adjoint_propagation_factors: replay AdamW
            # forward EMA on the reconstructed batch_grads to derive m̂, v̂.
            m_hats, v_hats = [], []
            _m_w = opt_state.get("m_warmup")
            _v_w = opt_state.get("v_warmup")
            if _m_w is not None and _v_w is not None:
                # warmup_k>0: replicate the (m, v) AdamW saw at start of training.
                m = _m_w.detach().clone()
                v = _v_w.detach().clone()
            else:
                m = torch.zeros(d, dtype=dtype)
                if train_cfg.v_init != 0.0:
                    v = torch.full((d,), train_cfg.v_init, dtype=dtype)
                else:
                    v = torch.zeros(d, dtype=dtype)
            for k in range(K):
                g_bg = g_list[k]
                m = mu1 * m + (1 - mu1) * g_bg
                v = mu2 * v + (1 - mu2) * g_bg * g_bg
                bc1 = 1 - mu1 ** (k + 1)
                bc2 = 1 - mu2 ** (k + 1)
                m_hats.append(m / bc1)
                v_hats.append(v / bc2)
        else:
            m_hats = opt_state["m_hat"]
            v_hats = opt_state["v_hat"]

        A_list, B_list = [], []
        for k in range(K):
            m_hat = m_hats[k]
            v_hat = v_hats[k]
            sqrt_v = torch.sqrt(v_hat)
            denom = sqrt_v + eps
            bc1 = 1 - mu1 ** (k + 1)
            bc2 = 1 - mu2 ** (k + 1)
            if train_cfg.no_v_normalization:
                # update = m̂ → A_k = (1-μ1)/bc1 (constant per coord), B_k = 0.
                A_k = torch.full_like(m_hat, (1 - mu1) / bc1)
                B_k = torch.zeros_like(m_hat)
            else:
                A_k = (1 - mu1) / bc1 / denom
                if vsqrt_noeps:
                    safe_sqrt_v = torch.where(sqrt_v > 0, sqrt_v,
                                              torch.full_like(sqrt_v, float('inf')))
                    B_k = (1 - mu2) / bc2 * m_hat / (denom ** 2 * safe_sqrt_v)
                else:
                    B_k = (1 - mu2) / bc2 * m_hat / (denom ** 3)
            A_list.append(A_k)
            B_list.append(B_k)

    # --- State (empty sums; representing k = K in 1-indexed, i.e. beyond last) ---
    U = torch.zeros(d, dtype=dtype)
    V = torch.zeros(d, dtype=dtype)
    W = torch.zeros(d, dtype=dtype)
    P_K = torch.zeros(d, dtype=dtype)
    Q_K = torch.zeros(d, dtype=dtype)
    c_scalar = 0.0  # will be initialized at the first iteration

    Z_next = torch.zeros(d, dtype=dtype)  # Z_{k+1}; at k=K-1 (first iter) = 0
    scores = torch.zeros(K, B, dtype=dtype)
    scores_direct = torch.zeros(K, B, dtype=dtype) if return_direct else None
    return_tracin = y_per_step is not None
    if return_tracin:
        assert y_per_step.shape == (K, d), (
            f"y_per_step must be (K={K}, d={d}); got {tuple(y_per_step.shape)}"
        )
        y_per_step = y_per_step.to(dtype)
    scores_tracin = torch.zeros(K, B, dtype=dtype) if return_tracin else None

    # ── Direct-only short-circuit ─────────────────────────────────────
    # Skips the chain (no Z_next/HVP, no U/V/W accumulators) AND skips the
    # full (B, d) per-event Jacobian. The only quantity needed per step is
    # the scalar projection (g_z · α_direct(k)) for each event z, which is
    # exactly one batched JVP through rnn_log_pi_batched at direction
    # α_direct(k). JVP cost ≈ one forward+backward per step (vs jacrev's
    # ~B forward+backwards), so this is ~B× cheaper than the chain path.
    if direct_only:
        # When y_per_step is provided, this short-circuit computes TracIn
        # scores instead of Direct (same propagator S_K, per-step y_k = ∇f(θ^(k-1))
        # instead of fixed y = ∇f(θ^(K))).
        tracin_mode = y_per_step is not None
        if tracin_mode:
            assert y_per_step.shape == (K, d), (
                f"y_per_step must be (K={K}, d={d}); got {tuple(y_per_step.shape)}"
            )
            y_per_step = y_per_step.to(dtype)
        # 1) Pre-compute α_direct(k) for all k via the AdamW recurrence.
        alpha_direct_list = [None] * K
        c_scalar_d = 0.0
        P_d = torch.zeros(d, dtype=dtype)
        Q_d = torch.zeros(d, dtype=dtype)
        for k in range(K - 1, -1, -1):
            if k == K - 1:
                c_scalar_d = lrs[K - 1]
            else:
                eta_k = lrs[k]
                eta_kp1 = lrs[k + 1]
                ratio = eta_k / eta_kp1
                c_scalar_d = ratio * (1 - eta_kp1 * wd) * c_scalar_d
            P_d = mu1 * P_d + c_scalar_d * A_list[k]
            Q_d = mu2 * Q_d + c_scalar_d * B_list[k]
            S_K_d = P_d - g_list[k] * Q_d
            alpha_direct_list[k] = -S_K_d * (y_per_step[k] if tracin_mode else y)

        # 2) For each step, one batched JVP gives (g_z · α_direct(k)) for all events.
        from torch.func import jvp
        from tqdm import tqdm as _tqdm
        scores_only_direct = torch.zeros(K, B, dtype=dtype)
        mask_kw = _mask_kwargs(env.cfg)
        for k in _tqdm(range(K), desc="direct JVP", leave=False, disable=K < 50):
            h = history[k]
            x_batch = env.x[h["state_idx"]].repeat_interleave(
                train_cfg.rollout_n, dim=0,
            )
            actions = h["actions"]
            def f(t):
                return rnn_log_pi_batched(t, layout, x_batch, actions, **mask_kw)
            _, jvp_out = jvp(
                f, (theta_seq[k].detach(),), (alpha_direct_list[k],),
            )   # jvp_out: (B,) — directional derivative ∂log π/∂θ · α_direct
            scores_only_direct[k] = -(cr_list[k] * h["advantages"]
                                       / total_tokens) * jvp_out
        return scores_only_direct

    # Training steps 0-indexed: k ∈ {0, ..., K-1}. "Last" step = K-1.
    # Loop k from K-1 (first iter) down to 0.
    from tqdm import tqdm
    desc = "adjoint sweep" + (" (strict)" if strict else " (loose)")
    if direct_only: desc = "direct sweep"
    elif force_include_fisher is False: desc = "hess-only sweep"
    elif fisher_mode != "realized": desc += f" ({fisher_mode} on-policy)"
    if fisher_mode == "aug" and not aug:
        raise ValueError("fisher_mode='aug' needs aug={'schedule': {k: J}, 'seed': int}")
    for k in tqdm(range(K - 1, -1, -1), desc=desc, total=K, leave=False,
                   disable=not verbose and K < 50):
        # ---- (1) Transition state k+1 -> k ----
        if k == K - 1:
            c_scalar = lrs[K - 1]  # c_{(K-1)→(K-1)} = η^(K-1)
            # W, P_K, Q_K, U, V start from 0 ("empty sum" state)
            # No Z_{k+1}, no A_{k+1}, so:
            W_new = torch.zeros_like(W)
        else:
            # c_{k→K-1} = (η_k / η_{k+1}) (1 - η_{k+1} λ) c_{k+1→K-1}
            # The η ratio matters for cosine annealing; reduces to 1 for constant η.
            eta_k = lrs[k]
            eta_kp1 = lrs[k + 1]
            ratio = eta_k / eta_kp1
            c_scalar = ratio * (1 - eta_kp1 * wd) * c_scalar
            # W carries Σ (Hessian propagator terms scaled by leading η). When we
            # move from iter k+1 to iter k, the leading η factor on every term
            # changes from η_{k+1} to η_k. So we scale the whole W expression by
            # the same η_k/η_{k+1} ratio that c_scalar uses. The new contribution
            # at this iter (η_{k+1}·Z_next from step k+1) gets the same scaling,
            # which collapses to η_k·Z_next as needed.
            W_new = ratio * (eta_kp1 * Z_next + (1 - eta_kp1 * wd) * W)

        W = W_new
        P_K = mu1 * P_K + c_scalar * A_list[k]
        Q_K = mu2 * Q_K + c_scalar * B_list[k]
        U = mu1 * U + A_list[k] * W
        V = mu2 * V + B_list[k] * W

        # ---- (2) Assemble α_k ----
        g_k = g_list[k]
        S_K = P_K - g_k * Q_K
        alpha_k = -S_K * y - U + g_k * V

        # ---- (3) Compute Z_k for next iteration (if k > 0) ----
        if k > 0:
            Z_next = _compute_Z_at_step(
                theta_seq[k], layout, env, history[k], train_cfg,
                per_event_grads[k], alpha_k, include_fisher=include_fisher,
                fisher_mode=fisher_mode, step=k, aug=aug,
            )
            # Chain Jacobian J_k inherits cr_k as scalar prefactor (matches
            # production: cr_k multiplies the per-step update, hence its θ-derivative).
            Z_next = cr_list[k] * Z_next

        # ---- (4) Stream per-event scores ----
        # v_k(z) = -(cr_k · A(z)/T) g_z  (matches core.py:2007 direct term)
        v_kz = -(cr_list[k] * history[k]["advantages"].unsqueeze(1)
                 / total_tokens) * per_event_grads[k]  # (B, d)
        scores[k] = v_kz @ alpha_k

        if return_direct:
            # Direct = no-chain version of α_k: drops the U, V Hessian/Fisher
            # accumulators, leaving only the per-step S_K_k · y term — i.e. the
            # immediate first-order effect of perturbing event z at step k on
            # θ_K, ignoring how that perturbation propagates through subsequent
            # gradient steps. Matches the main pipeline's "direct" path
            # (core.compute_vector_deltas with no chain coupling: just
            # `(cr_k/T_k) * grads_k * S_k`).
            alpha_direct = -S_K * y
            scores_direct[k] = v_kz @ alpha_direct

        if return_tracin:
            # Identical propagator to Direct, but eval-gradient is taken at
            # θ^(k-1) (= theta_seq[k]) instead of θ^(K). Reduces to the
            # paper's I_Direct = -(η/B)<∇L(θ^(k-1),τ), ∇f(θ^(k-1))> for
            # SGD constant-LR (S_K → η).
            alpha_tracin = -S_K * y_per_step[k]
            scores_tracin[k] = v_kz @ alpha_tracin

        if verbose and k in {K - 1, K // 2, 0}:
            print(f"    adjoint k={k}: ||α_k||={alpha_k.norm().item():.4e}  "
                  f"||Z_next||={Z_next.norm().item():.4e}")

    if return_direct and return_tracin:
        return scores, scores_direct, scores_tracin
    if return_direct:
        return scores, scores_direct
    if return_tracin:
        return scores, scores_tracin
    return scores


def _fixed_state_pool(env_cfg, train_cfg):
    """The fixed cycling permutation train()/train_seeds() draw (first draw of a fresh state_gen)."""
    state_gen = torch.Generator(device=torch.get_default_device()).manual_seed(train_cfg.state_seed)
    n_eff = train_cfg.n_batches * train_cfg.state_batch_size
    return _state_pool_perm(env_cfg.n_states, n_eff, train_cfg.state_seed, state_gen)


def _compute_per_seed_intervention_scales(picks_from: str, method: str,
                                          alpha: float, train_cfg, n_seeds: int,
                                          env_cfg, norm_scope: str = "global") -> tuple:
    """Build the per-seed (n_seeds, n_states) intervention-scale matrix from a
    paired_validation JSON. Shared by training_curve and paired_validation so
    composing a 1st-pass V2 reweighting with a 2nd-pass V2 reweighting uses
    one source of truth for the formula.

    Returns (scales_np, _M_tc, meta_dict) where scales_np[s, i] =
    1 + alpha · I(i, s) / mean_abs_per_seed(s), and _M_tc is the per-seed
    per-state influence matrix actually used (handy for diagnostics).
    norm_scope="batch": the denominator is instead the mean |I(., s)| over the
    state_batch states sharing i's training step (its fixed cycling batch)."""
    import numpy as _np
    import json as _json
    with open(picks_from) as _f:
        _pv = _json.load(_f)
    _items = _pv["items"]
    _pv_seeds = list(range(
        _pv["config"]["base_seed"],
        _pv["config"]["base_seed"] + _pv["config"]["n_seeds"],
    )) if not isinstance(_pv["config"]["base_seed"], list) else None
    if _pv_seeds is None:
        _pv_seeds = []
        for lo, hi in _pv["config"]["shard_seed_ranges"]:
            _pv_seeds.extend(range(lo, hi + 1))
    _seed_to_col = {s: i for i, s in enumerate(_pv_seeds)}
    _tc_seed_list = [train_cfg.seed + i for i in range(n_seeds)]
    for s in _tc_seed_list:
        if s not in _seed_to_col:
            raise ValueError(
                f"per_seed picks_from: seed {s} not in JSON "
                f"(covers {_pv_seeds[0]}..{_pv_seeds[-1]})"
            )
    _pv_states = [int(it["state_idx"]) for it in _items]
    _M = _np.array(
        [it["predicted_per_seed"][method] for it in _items], dtype=float,
    )                                                          # (n_states, n_pv_seeds)
    cols_for_tc = _np.array(
        [_seed_to_col[s] for s in _tc_seed_list], dtype=int,
    )                                                          # (n_seeds,)
    _M_tc = _M[:, cols_for_tc]                                 # (n_states, n_seeds)
    mean_abs_per_seed = _np.mean(_np.abs(_M_tc), axis=0)       # (n_seeds,)
    scales_np = _np.ones((n_seeds, env_cfg.n_states), dtype=float)
    if norm_scope == "global":
        for i, sid in enumerate(_pv_states):
            for j in range(n_seeds):
                denom = mean_abs_per_seed[j] if mean_abs_per_seed[j] > 0 else 1.0
                scales_np[j, int(sid)] = (
                    1.0 + float(alpha) * float(_M_tc[i, j]) / float(denom)
                )
    elif norm_scope == "batch":
        if train_cfg.n_batches is None:
            raise ValueError("norm_scope='batch' needs a fixed cycling pool (--n_batches)")
        pool = _fixed_state_pool(env_cfg, train_cfg).cpu().numpy()
        row_of = {sid: i for i, sid in enumerate(_pv_states)}
        S = train_cfg.state_batch_size
        for b in range(train_cfg.n_batches):
            members = [int(s) for s in pool[b * S:(b + 1) * S]]
            have = [s in row_of for s in members]
            if not any(have):      # whole batch outside the influence window: left at scale 1
                continue
            if not all(have):
                raise ValueError(f"norm_scope='batch': batch {b} only partly has influences in {picks_from}")
            rows = [row_of[s] for s in members]
            denom_b = _np.mean(_np.abs(_M_tc[rows]), axis=0)  # (n_seeds,)
            for i in rows:
                for j in range(n_seeds):
                    denom = denom_b[j] if denom_b[j] > 0 else 1.0
                    scales_np[j, _pv_states[i]] = (
                        1.0 + float(alpha) * float(_M_tc[i, j]) / float(denom)
                    )
    else:
        raise ValueError(f"norm_scope must be 'global' or 'batch', got {norm_scope!r}")
    sc_arr = scales_np.flatten()
    meta = {
        "alpha": float(alpha),
        "n_states": len(_pv_states),
        "n_seeds": int(n_seeds),
        "method": method,
        "source_json": picks_from,
        "scale_min": float(sc_arr.min()),
        "scale_max": float(sc_arr.max()),
        "scale_mean": float(sc_arr.mean()),
        "n_sign_flipped": int((sc_arr < 0).sum()),
        "n_zeroed_or_below": int((sc_arr <= 0).sum()),
    }
    if norm_scope != "global":   # key only off-default, so global outputs keep their old bytes
        meta["norm_scope"] = norm_scope
    return scales_np, _M_tc, meta


def training_curve(env_cfg: EnvConfig, train_cfg: TrainConfig, hidden_dim, embed_dim,
                   seed_vectorize: bool = False,
                   init_seed=1, n_seeds=3,
                   out_dir="runs/training_curve",
                   ablate_picks_path: str = None,
                   ablate_state_idxs: list = None,
                   intervention_alpha: float = None,
                   first_pass_picks_path: str = None,
                   first_pass_alpha: float = None,
                   per_seed_ablate_picks_from: str = None,
                   per_seed_ablate_bottom_k: int = None,
                   per_seed_ablate_method: str = "adjoint",
                   keep_positive_picks: bool = False,
                   per_seed_first_pass_picks_from: str = None,
                   per_seed_first_pass_method: str = "adjoint",
                   per_seed_first_pass_alpha: float = None,
                   per_seed_first_pass_composition: str = "multiplicative",
                   per_seed_intervention_picks_from: str = None,
                   per_seed_intervention_method: str = "adjoint",
                   per_seed_intervention_norm: str = "global"):
    """Replay sanity_snr's training trajectory and record f(θ_k) at every step.

    Standalone — no attribution / SNR / picker work. Mirrors the seed setup of
    sanity_snr (shared state_seed, train_seed in [seed, seed+n_seeds)) so curves
    can be cross-referenced with attribution outputs from a sanity_snr run on
    the same config.

    If ablate_picks_path or ablate_state_idxs is set, runs TWO passes (paired
    seeds):
      - Pass 1: baseline (no ablation) → f_baseline_per_step
      - Pass 2: ablate the given state_idxs → f_ablated_per_step
    and writes both curves + paired Δf with their SE bands.

    Args:
      ablate_picks_path: path to picks JSON (same schema as picker output).
      ablate_state_idxs: alternative direct list of state_idxs (overrides picks).
    Ablations and interventions apply at every training step.

    Writes:
      {out_dir}/training_curves/{exp_name}/f_curve.json
      {out_dir}/training_curves/{exp_name}/training_curve.png
    """
    import os as _os
    import json as _json
    import numpy as _np

    env = LinearContextualMDP(env_cfg)
    layout = make_theta_layout(
        env_cfg.feature_dim, hidden_dim, embed_dim, env_cfg.n_actions,
    )
    theta_init = init_theta(layout, seed=init_seed)
    layout, theta_init = apply_lora(layout, theta_init, train_cfg)

    rnn_prefix = "rnn_jackpot" if env_cfg.jackpot_value > 0 else "rnn"
    exp_name = (f"{rnn_prefix}_{train_cfg.optimizer}_lr{train_cfg.lr}_"
                f"H{env_cfg.horizon}_A{env_cfg.n_actions}_"
                f"bs{train_cfg.state_batch_size}_n{train_cfg.rollout_n}_"
                f"nb{train_cfg.n_batches}")
    curve_dir = _os.path.join(out_dir, "training_curves", exp_name)
    _os.makedirs(curve_dir, exist_ok=True)

    # ---- Resolve ablation / intervention ----
    abl_idxs = None
    intervention_pairs = None   # tuple of (state_idx, scale)
    intervention_meta = None    # dict for output JSON
    per_seed_ablate_mask = None
    _per_seed_picks_meta = None
    per_seed_intervention_scales_tensor = None  # (n_seeds, n_states) float
    _per_seed_interv_meta = None
    if per_seed_intervention_picks_from is not None:
        # V2 alpha-sweep: per-seed continuous reweighting. For each seed s,
        # scale[s, i] = 1 + intervention_alpha * I(i, s), where I(i, s) is the
        # per-seed predicted_per_seed[<method>] from the paired_validation JSON.
        # Optional 2nd-pass composition with --per_seed_first_pass_*:
        # composite scale[s, i] = (1 + α₁·I₁/d₁) · (1 + α₂·I₂/d₂).
        # Mutually exclusive with --ablation_picks / --ablate_state_idxs /
        # --per_seed_ablate_picks_from.
        if intervention_alpha is None:
            raise ValueError(
                "per_seed_intervention_picks_from requires --intervention_alpha"
            )
        scales_np, _, _per_seed_interv_meta = _compute_per_seed_intervention_scales(
            per_seed_intervention_picks_from, per_seed_intervention_method,
            intervention_alpha, train_cfg, n_seeds, env_cfg,
            norm_scope=per_seed_intervention_norm,
        )
        _per_seed_interv_meta["composition"] = "per_seed_single_pass"
        # Optional 1st-pass per-seed reweighting composed multiplicatively.
        # Use case: 2-pass diminishing-returns study (run paired_validation on
        # a 1st-pass-reweighted policy → use its attributions for 2nd pass →
        # multiply both reweightings on the per-event advantage at training time).
        if per_seed_first_pass_picks_from is not None:
            if per_seed_first_pass_alpha is None:
                raise ValueError(
                    "per_seed_first_pass_picks_from requires "
                    "--per_seed_first_pass_alpha"
                )
            fp_scales_np, _, _fp_meta = _compute_per_seed_intervention_scales(
                per_seed_first_pass_picks_from, per_seed_first_pass_method,
                per_seed_first_pass_alpha, train_cfg, n_seeds, env_cfg,
            )
            if per_seed_first_pass_composition == "multiplicative":
                # (1 + α₁·I₁/d₁) · (1 + α₂·I₂/d₂)
                scales_np = scales_np * fp_scales_np
                _per_seed_interv_meta["composition"] = "per_seed_two_pass_multiplicative"
            elif per_seed_first_pass_composition == "additive":
                # 1 + α₁·I₁/d₁ + α₂·I₂/d₂ = scale_1st + scale_2nd − 1
                scales_np = scales_np + fp_scales_np - 1.0
                _per_seed_interv_meta["composition"] = "per_seed_two_pass_additive"
            else:
                raise ValueError(
                    f"per_seed_first_pass_composition must be "
                    f"'multiplicative' or 'additive', got "
                    f"{per_seed_first_pass_composition!r}"
                )
            _per_seed_interv_meta["first_pass"] = _fp_meta
        per_seed_intervention_scales_tensor = torch.tensor(scales_np, dtype=torch.float32)
    elif intervention_alpha is not None:
        # Continuous-intervention mode (factor = 1 + alpha * mean_influence per state).
        # Triggered whenever --intervention_alpha is explicitly set. Optional
        # composition with a first-pass intervention via --first_pass_picks +
        # --first_pass_alpha: combined scale[s] = (1 + α₁·m_first[s]) · (1 + α₂·m_second[s]),
        # missing factor on either side defaults to 1. Multiplicative composition
        # reflects "apply each reweighting in sequence to the per-event advantage."
        if ablate_picks_path is None:
            raise ValueError("intervention_alpha requires --ablation_picks "
                             "(picks JSON with mean_influence per state)")

        def _scales_from_picks(path, alpha):
            with open(path) as f:
                d = _json.load(f)
            its = d["items"]
            if not its or "mean_influence" not in its[0]:
                raise ValueError(f"intervention picks {path} require 'mean_influence' per state")
            return ({int(it["state_idx"]): 1.0 + alpha * float(it["mean_influence"])
                     for it in its}, its)

        second_scales, second_items = _scales_from_picks(ablate_picks_path, intervention_alpha)
        first_scales = {}
        if first_pass_picks_path is not None:
            if first_pass_alpha is None:
                raise ValueError("--first_pass_picks requires --first_pass_alpha")
            first_scales, _ = _scales_from_picks(first_pass_picks_path, first_pass_alpha)

        all_sids = set(second_scales) | set(first_scales)
        combined = {sid: second_scales.get(sid, 1.0) * first_scales.get(sid, 1.0)
                    for sid in all_sids}
        intervention_pairs = tuple(sorted(combined.items()))

        ms_arr = _np.array([float(it["mean_influence"]) for it in second_items])
        sc_arr = _np.array([sc for _, sc in intervention_pairs])
        intervention_meta = {
            "alpha": float(intervention_alpha),
            "n_states": len(intervention_pairs),
            "n_negative_m_second": int((ms_arr < 0).sum()),
            "n_positive_m_second": int((ms_arr > 0).sum()),
            "m_min_second": float(ms_arr.min()),
            "m_max_second": float(ms_arr.max()),
            "scale_min_combined": float(sc_arr.min()),
            "scale_max_combined": float(sc_arr.max()),
            "n_sign_flipped_combined": int((sc_arr < 0).sum()),
            "n_zeroed_or_below_combined": int((sc_arr <= 0).sum()),
            "picks_path": ablate_picks_path,
            "first_pass_picks_path": first_pass_picks_path,
            "first_pass_alpha": float(first_pass_alpha) if first_pass_alpha is not None else None,
            "composition": "multiplicative_first_x_second" if first_pass_picks_path else "single_pass",
        }
    elif per_seed_ablate_picks_from is not None:
        # Per-seed ablation: each seed s gets its OWN bottom-K state list,
        # selected from its column of predicted_per_seed[<method>] in the
        # given paired_validation JSON. The training_curve seed_list (built
        # below as [train_cfg.seed, ..., +n_seeds-1]) must align with the
        # paired_validation JSON's seed list (base_seed..base_seed+n_seeds-1)
        # OR be a slice of it; we look up each seed by absolute seed value
        # so partial alignment works as long as every seed is covered.
        if per_seed_ablate_bottom_k is None:
            raise ValueError(
                "per_seed_ablate_picks_from requires --per_seed_ablate_bottom_k"
            )
        with open(per_seed_ablate_picks_from) as _f:
            _pv = _json.load(_f)
        _items = _pv["items"]
        _pv_seeds = list(range(
            _pv["config"]["base_seed"],
            _pv["config"]["base_seed"] + _pv["config"]["n_seeds"],
        )) if not isinstance(_pv["config"]["base_seed"], list) else None
        if _pv_seeds is None:
            # Merged JSON: base_seed is a list of shard offsets; flatten the
            # shard seed_ranges into a single list of absolute seeds.
            _pv_seeds = []
            for lo, hi in _pv["config"]["shard_seed_ranges"]:
                _pv_seeds.extend(range(lo, hi + 1))
        _seed_to_col = {s: i for i, s in enumerate(_pv_seeds)}
        # NOTE: training_curve's seed_list is built below from train_cfg.seed.
        # We replicate it here to compute the per-seed mask.
        _tc_seed_list = [train_cfg.seed + i for i in range(n_seeds)]
        for s in _tc_seed_list:
            if s not in _seed_to_col:
                raise ValueError(
                    f"per_seed_ablate_picks_from: seed {s} not in JSON "
                    f"(covers {_pv_seeds[0]}..{_pv_seeds[-1]})"
                )
        _pv_states = [int(it["state_idx"]) for it in _items]
        # Build matrix of per-seed adjoint values (n_states, n_pv_seeds).
        _M = _np.array(
            [it["predicted_per_seed"][per_seed_ablate_method] for it in _items],
            dtype=float,
        )
        # For each training-curve seed, pick the K state_idxs with the
        # SMALLEST signed values (bottom-K by signed predicted I). This is
        # the per-seed analog of the population-mean bottom-K used in (1).
        _per_seed_picks = []
        per_seed_mask_np = _np.zeros((n_seeds, env_cfg.n_states), dtype=bool)
        for i, s in enumerate(_tc_seed_list):
            col = _seed_to_col[s]
            vals = _M[:, col]
            # argsort ascending → most-negative first.
            order = _np.argsort(vals)
            picks_i = [_pv_states[j] for j in order[:per_seed_ablate_bottom_k]]
            _per_seed_picks.append({"seed": s, "ablate_state_idxs": picks_i})
            per_seed_mask_np[i, picks_i] = True
        per_seed_ablate_mask = torch.tensor(per_seed_mask_np, dtype=torch.bool)
        # Stash for later use in _run_one_pass / output metadata
        _per_seed_picks_meta = {
            "source_json": per_seed_ablate_picks_from,
            "method": per_seed_ablate_method,
            "bottom_k": int(per_seed_ablate_bottom_k),
            "per_seed_picks": _per_seed_picks,
        }
        # Skip the regular abl_idxs path (per-seed handled separately).
        abl_idxs = None
    elif ablate_state_idxs is not None:
        abl_idxs = sorted(int(s) for s in ablate_state_idxs)
    elif ablate_picks_path is not None:
        with open(ablate_picks_path) as f:
            picks_data = _json.load(f)
        items = picks_data["items"]
        # Filter to negative-mean_influence picks only. The "bottom-K harmful"
        # interpretation requires negative aggregate influence; positive picks
        # would contradict the framing. Pass keep_positive_picks=True to skip
        # this filter (useful for K-saturation sweeps where large K naturally
        # includes some non-negative picks).
        if items and "mean_influence" in items[0] and not keep_positive_picks:
            n_total = len(items)
            items_neg = [it for it in items if float(it["mean_influence"]) < 0]
            if len(items_neg) < n_total:
                print(f"  WARNING: picks JSON has K={n_total} items but only "
                      f"{len(items_neg)} have negative mean_influence. "
                      f"Truncating ablation to those {len(items_neg)} negative-"
                      f"influence states; the remaining {n_total - len(items_neg)} "
                      f"non-negative pick(s) are not ablated.")
            items = items_neg
        abl_idxs = sorted({int(item["state_idx"]) for item in items})

    print(f"[training_curve] {exp_name}")
    print(f"  n_seeds={n_seeds}, K={train_cfg.n_train_steps}, "
          f"shared state_seed={train_cfg.state_seed}, "
          f"seed_vectorize={seed_vectorize and train_cfg.optimizer in ('sgd', 'adamw')}")
    if abl_idxs is not None:
        src = "ablate_state_idxs" if ablate_state_idxs is not None else f"picks={ablate_picks_path}"
        print(f"  ablation: {len(abl_idxs)} state_idxs from {src}")
    if intervention_pairs is not None:
        print(f"  intervention: alpha={intervention_alpha}"
              + (f", first_pass_alpha={first_pass_alpha} (composed multiplicatively)"
                 if first_pass_picks_path else "")
              + f", scaling {intervention_meta['n_states']} states "
              f"(second-pass: {intervention_meta['n_negative_m_second']} neg, "
              f"{intervention_meta['n_positive_m_second']} pos); "
              f"combined scale range=[{intervention_meta['scale_min_combined']:.3f}, "
              f"{intervention_meta['scale_max_combined']:.3f}], "
              f"sign-flipped={intervention_meta['n_sign_flipped_combined']}")

    use_seed_vec = seed_vectorize and train_cfg.optimizer in ("sgd", "adamw")
    seed_list = list(range(train_cfg.seed, train_cfg.seed + n_seeds))

    def _run_one_pass(label: str, abl_idxs_pass, interv_pairs_pass=None,
                      per_seed_mask_pass=None,
                      per_seed_interv_scales_pass=None):
        """Run one pass of train_seeds + per-step f eval. Returns (n_seeds, K+1)."""
        print(f"  ── pass [{label}]: training + per-step f over {n_seeds} seeds …",
              flush=True)
        if per_seed_mask_pass is not None or per_seed_interv_scales_pass is not None:
            tcfg = dataclasses.replace(train_cfg, seed=seed_list[0],
                                       ablate_state_idxs=None,
                                       intervention_scales=None)
        elif abl_idxs_pass is None and interv_pairs_pass is None:
            tcfg = dataclasses.replace(train_cfg, seed=seed_list[0],
                                       ablate_state_idxs=None,
                                       intervention_scales=None)
        elif interv_pairs_pass is not None:
            tcfg = dataclasses.replace(train_cfg, seed=seed_list[0],
                                       ablate_state_idxs=None,
                                       intervention_scales=interv_pairs_pass)
        else:
            tcfg = dataclasses.replace(train_cfg, seed=seed_list[0],
                                       ablate_state_idxs=frozenset(abl_idxs_pass),
                                       intervention_scales=None)
        if use_seed_vec:
            sv_out_local = train_seeds(env, theta_init, layout, tcfg,
                                       n_seeds=n_seeds, train_seeds_list=seed_list,
                                       per_seed_ablate_mask=per_seed_mask_pass,
                                       per_seed_intervention_scales=per_seed_interv_scales_pass)
            K_plus_1 = len(sv_out_local[0][1])
            f_arr = _np.zeros((n_seeds, K_plus_1), dtype=float)
            for k in range(K_plus_1):
                theta_stack_k = torch.stack(
                    [sv_out_local[n][1][k] for n in range(n_seeds)], dim=0)
                f_arr[:, k] = _compute_f_per_seed_stack(
                    theta_stack_k, layout, env).cpu().numpy()
            return f_arr
        # Sequential fallback
        f_rows = []
        for seed in seed_list:
            tcfg_s = dataclasses.replace(tcfg, seed=seed)
            _, theta_seq, _ = train(env, theta_init, layout, tcfg_s)
            row = []
            for theta_k in theta_seq:
                with torch.no_grad():
                    _, f_val = compute_eval_gradient_heldout(theta_k, layout, env)
                row.append(f_val)
            f_rows.append(row)
        return _np.array(f_rows)

    # ---- Run pass(es) ----
    f_baseline = _run_one_pass("baseline", None, None)
    if per_seed_intervention_scales_tensor is not None:
        f_ablated = _run_one_pass("intervention_per_seed", None, None,
                                  per_seed_interv_scales_pass=per_seed_intervention_scales_tensor)
    elif intervention_pairs is not None:
        f_ablated = _run_one_pass("intervention", None, intervention_pairs)
    elif per_seed_ablate_mask is not None:
        f_ablated = _run_one_pass("ablated_per_seed", None, None,
                                  per_seed_mask_pass=per_seed_ablate_mask)
    elif abl_idxs is not None:
        f_ablated = _run_one_pass("ablated", abl_idxs, None)
    else:
        f_ablated = None
    K_plus_1 = f_baseline.shape[1]
    steps = _np.arange(K_plus_1)

    # ---- Save JSON ----
    out_json = {
        "exp_name": exp_name,
        "config": {
            "K": train_cfg.n_train_steps, "H": env_cfg.horizon,
            "A": env_cfg.n_actions, "lr": train_cfg.lr,
            "rollout_n": train_cfg.rollout_n, "n_batches": train_cfg.n_batches,
            "state_seed": train_cfg.state_seed, "init_seed": init_seed,
            "n_seeds": n_seeds, "optimizer": train_cfg.optimizer,
        },
        "seeds": seed_list,
        "f_per_step_baseline": f_baseline.tolist(),
    }
    if f_ablated is not None:
        if _per_seed_interv_meta is not None:
            out_json["intervention"] = {
                "mode": "per_seed",
                **_per_seed_interv_meta,
            }
        elif intervention_pairs is not None:
            out_json["intervention"] = {
                **intervention_meta,
            }
        elif _per_seed_picks_meta is not None:
            out_json["ablation"] = {
                "mode": "per_seed",
                **_per_seed_picks_meta,
            }
        else:
            out_json["ablation"] = {
                "ablate_state_idxs": abl_idxs,
                "picks_path": ablate_picks_path,
            }
        out_json["f_per_step_ablated"] = f_ablated.tolist()
        out_json["delta_f_per_step"] = (f_ablated - f_baseline).tolist()
    json_path = _os.path.join(curve_dir, "f_curve.json")
    with open(json_path, "w") as f:
        _json.dump(out_json, f, indent=2)
    print(f"  → {json_path}")


def paired_validation(env_cfg: EnvConfig, train_cfg: TrainConfig,
                      hidden_dim: int, embed_dim: int,
                      init_seed: int, n_seeds: int,
                      out_dir: str,
                      validation_states: "list[int] | None" = None,
                      y_seed: int = 42,
                      compute_adjoint: bool = True,
                      compute_direct: bool = True,
                      compute_hessonly: bool = True,
                      compute_if: bool = False,
                      compute_tracin: bool = False,
                      compute_exact_onpol: bool = False,
                      compute_fullgroup_onpol: bool = False,
                      aug: "dict | None" = None,
                      if_solver: str = "exact",
                      if_damping: float = 0.05,  # matches section3_1 5-method JSONs; was 1e-4
                      cg_iters: int = 200,
                      cg_tol: float = 1e-6,
                      use_vmap: bool = False,
                      seed_vectorize: bool = False,
                      ablation_seed_offset: int = 0,
                      load_influence_from: "str | None" = None,
                      skip_ablation: bool = False,
                      per_seed_intervention_picks_from: "str | None" = None,
                      per_seed_intervention_method: str = "adjoint",
                      intervention_alpha: "float | None" = None,
                      gt_states: "list[int] | None" = None):
    """Strictly-paired influence-vs-ablation validation (influences summed, and ablations applied, over all steps).

    gt_states: run the ground-truth ablations only for these states (a subset of validation_states);
    predicted influences are still written for every validation state, with delta_f None elsewhere.

    For each training seed s ∈ {1, ..., n_seeds}:
      1. Train baseline at seed s.
      2. Compute per-state aggregated influence at seed s (adjoint, direct,
         hess-only, optionally IF).
      3. Compute f_baseline = f(θ_K^{(s)}).
      4. For each state i ∈ validation_states:
           a. Train ABLATED at SAME seed s with state i's advantage zeroed.
              Paired rollout-RNG with baseline → variance-reduced Δf.
           b. f_ablated = f(θ_K^{ablated, s, i});  Δf_{i,s} = f_ablated − f_baseline.

    Saves JSON with per-(state, seed, method) arrays so downstream plotting
    can compute paired residuals r_{i,s} = (−Î_{m, i, s}) − Δf_{i, s} whose
    cross-seed variance is much smaller than var(Δf_{i, ·}) — what's needed
    to see whether each method's prediction tracks per-seed Δf fluctuation.

    Seeding (all controlled, all fixed across the call):
      - theta_init: from `init_seed` (single starting point).
      - state pool: from `train_cfg.state_seed` (shared across all runs).
      - rollout RNG: from `train_cfg.seed + (s - 1)` for seed s (baseline and
        ablated runs at the same s share the same per-seed Generator → paired
        rollouts up until the ablation mask diverges).
      - y direction: from `y_seed` (single y across all seeds and states).

    Output JSON format:
      {
        "config": {...},
        "y_seed": ..., "init_seed": ..., "n_seeds": ...,
        "validation_states": [int],
        "items": [
          {
            "state_idx": int,
            "delta_f_per_seed": [float, ...],            # length n_seeds
            "predicted_per_seed": {
              "adjoint": [float, ...],
              "direct": [float, ...]   # if compute_direct
              "hessonly": [float, ...] # if compute_hessonly
              "if": [float, ...]       # if compute_if
            }
          },
          ...
        ]
      }
    """
    import os as _os
    import json as _json
    import math as _math
    import numpy as _np
    _os.makedirs(out_dir, exist_ok=True)

    # ── Setup (fixed across all seeds) ───────────────────────────────────
    env = LinearContextualMDP(env_cfg)
    layout = make_theta_layout(
        env_cfg.feature_dim, hidden_dim, embed_dim, env_cfg.n_actions,
    )
    theta_init = init_theta(layout, seed=init_seed)
    layout, theta_init = apply_lora(layout, theta_init, train_cfg)
    d = theta_init.numel()
    dtype = theta_init.dtype

    # y (eval direction) is computed PER SEED inside the influence loop as
    # y_s = ∇_θ f(θ_K^{(s)}). This matches the sanity_snr / ablation_sweep
    # pipeline: each seed's per-event scores use that seed's eval-gradient
    # direction. A fixed random y was previously used here, which made
    # predicted I uncorrelated with Δf by construction.

    if validation_states is None:
        validation_states = list(range(env_cfg.n_states))
    n_val = len(validation_states)
    gt_set = None
    if gt_states is not None:
        gt_set = {int(s) for s in gt_states}
        if not gt_set <= {int(s) for s in validation_states}:
            raise SystemExit("gt_states must be a subset of validation_states")
        print(f"  ground-truth ablations for {len(gt_set)} of {n_val} validation states")

    print(f"\n[paired_validation] {n_seeds} seeds × {n_val} states")
    print(f"  init_seed={init_seed}  state_seed={train_cfg.state_seed}  "
          f"y_seed={y_seed}")
    print(f"  K={train_cfg.n_train_steps}  H={env_cfg.horizon}  "
          f"A={env_cfg.n_actions}  lr={train_cfg.lr}  "
          f"optimizer={train_cfg.optimizer}")
    # NOTE: there used to be a legacy "addon mode" override here that
    # forcibly disabled compute_direct + compute_hessonly whenever
    # compute_adjoint=False, on the assumption that compute_adjoint=False
    # meant "only IF/TracIn." That coupling silently broke
    # --paired_validation_methods {direct,hessonly} (compute_adjoint=False,
    # compute_direct=True → override stripped direct → empty methods → SystemExit).
    # Now we trust callers to set compute_* explicitly; --only_if_tracin and
    # --paired_validation_methods already pass all five flags by name.
    print(f"  methods:{' adjoint' if compute_adjoint else ''}"
          f"{' + direct' if compute_direct else ''}"
          f"{' + hessonly' if compute_hessonly else ''}"
          f"{' + IF(' + if_solver + ',λ=' + str(if_damping) + ')' if compute_if else ''}"
          f"{' + tracin' if compute_tracin else ''}"
          f"{' + adjoint_exact' if compute_exact_onpol else ''}"
          f"{' + adjoint_fullgroup' if compute_fullgroup_onpol else ''}"
          f"{' + adjoint_aug' if aug else ''}")
    if (compute_exact_onpol or compute_fullgroup_onpol or aug) and load_influence_from is not None:
        raise SystemExit("exact / full-group / aug on-policy need the influence pass; "
                         "they cannot be combined with load_influence_from")
    if compute_exact_onpol and train_cfg.adv_std_norm:
        raise SystemExit("exact OnPol (eq. 4) assumes mean-centred advantages; not valid with adv_std_norm")
    if aug:
        print(f"  augOnPol: fresh replicates {aug['schedule_str']} (seed {aug['seed']})")

    # Pre-allocate per-state per-seed result containers.
    methods = []
    if compute_adjoint: methods.append("adjoint")
    if compute_direct: methods.append("direct")
    if compute_hessonly: methods.append("hessonly")
    if compute_if: methods.append("if")
    if compute_tracin: methods.append("tracin")
    if compute_exact_onpol: methods.append("adjoint_exact")
    if compute_fullgroup_onpol: methods.append("adjoint_fullgroup")
    if aug: methods.append("adjoint_aug")
    if not methods:
        raise SystemExit("paired_validation: no methods enabled — set at least one of "
                         "compute_adjoint/direct/hessonly/if/tracin to True")
    state_to_idx = {sid: i for i, sid in enumerate(validation_states)}
    delta_f_per_state_per_seed = [[None] * n_seeds for _ in validation_states]
    pred_per_state_per_seed = {
        m: [[None] * n_seeds for _ in validation_states] for m in methods
    }

    # ── Seed list (shared across baseline and ablation passes) ──────────
    base_seed = train_cfg.seed
    seed_list = [base_seed + i for i in range(n_seeds)]
    use_seed_vec = seed_vectorize and train_cfg.optimizer in ("sgd", "adamw")
    if seed_vectorize and not use_seed_vec:
        print(f"  [seed_vectorize requested but optimizer="
              f"{train_cfg.optimizer!r} unsupported; falling back to sequential]")
    print(f"  seed_vectorize={use_seed_vec}  use_vmap={use_vmap}")

    # ── Optional per-seed reweighting for the baseline policy ────────────
    # When set, the baseline training inside this paired_validation uses the
    # given V2 per-seed scales. Used for the 2-pass diminishing-returns
    # study: the attribution scores written below are then valid for the
    # 1st-pass-reweighted policy, suitable as input to a 2nd-pass
    # training_curve --per_seed_first_pass_picks_from.
    per_seed_interv_scales_tensor = None
    per_seed_interv_meta = None
    if per_seed_intervention_picks_from is not None:
        if intervention_alpha is None:
            raise ValueError(
                "paired_validation: per_seed_intervention_picks_from requires "
                "intervention_alpha"
            )
        _scales_np, _, per_seed_interv_meta = _compute_per_seed_intervention_scales(
            per_seed_intervention_picks_from, per_seed_intervention_method,
            intervention_alpha, train_cfg, n_seeds, env_cfg,
        )
        per_seed_interv_meta["composition"] = "per_seed_single_pass_baseline_reweighting"
        per_seed_interv_scales_tensor = torch.tensor(_scales_np, dtype=torch.float32)
        print(f"  per_seed_intervention active: method={per_seed_intervention_method} "
              f"α={intervention_alpha} scale range "
              f"[{per_seed_interv_meta['scale_min']:.3f}, "
              f"{per_seed_interv_meta['scale_max']:.3f}]")

    # ── Baseline pass: train n_seeds trajectories ────────────────────────
    cfg_base = dataclasses.replace(
        train_cfg, seed=base_seed, ablate_state_idxs=None,
    )
    f_baseline_per_seed = [None] * n_seeds
    per_seed_trajs = [None] * n_seeds  # (history, theta_seq, opt_state) per seed
    if use_seed_vec:
        print(f"\n  ── baseline: vectorized over {n_seeds} seeds ──")
        sv_out = train_seeds(env, theta_init, layout, cfg_base,
                             n_seeds=n_seeds, train_seeds_list=seed_list,
                             per_seed_intervention_scales=per_seed_interv_scales_tensor)
        for seed_idx in range(n_seeds):
            history, theta_seq, opt_state = sv_out[seed_idx]
            per_seed_trajs[seed_idx] = (history, theta_seq, opt_state)
            f_baseline_per_seed[seed_idx] = float(
                compute_eval_gradient_heldout(theta_seq[-1], layout, env)[1]
            )
            print(f"    seed {seed_list[seed_idx]}: f_baseline = "
                  f"{f_baseline_per_seed[seed_idx]:+.4e}")
    else:
        for seed_idx, s in enumerate(seed_list):
            print(f"\n  ── baseline seed {s} ({seed_idx + 1}/{n_seeds}) ──")
            cfg_s = dataclasses.replace(cfg_base, seed=s)
            history, theta_seq, opt_state = train(env, theta_init, layout, cfg_s)
            per_seed_trajs[seed_idx] = (history, theta_seq, opt_state)
            f_baseline_per_seed[seed_idx] = float(
                compute_eval_gradient_heldout(theta_seq[-1], layout, env)[1]
            )
            print(f"    f_baseline = {f_baseline_per_seed[seed_idx]:+.4e}")

    # ── Influence per seed (operates on a single trajectory each) ────────
    # Stored as per-(seed, sid) dicts so they can be looked up cheaply in the
    # per-state ablation pass below.
    per_state_scores = []  # list of dicts: {"adj": {sid: v}, "dir": ..., ...}
    per_seed_events = []   # per seed: {"scores": {key: (K, B) array | None}, "sids": per-step state ids}
    K = cfg_base.n_train_steps
    B = cfg_base.state_batch_size * cfg_base.rollout_n

    def _state_sums(ev):
        """Per-state totals of one seed's per-event scores over all steps."""
        out = {key: ({} if arr is not None else None) for key, arr in ev["scores"].items()}
        live = [(key, arr) for key, arr in ev["scores"].items() if arr is not None]
        for k in range(K):
            sids_k = ev["sids"][k]
            for z in range(B):
                sid = int(sids_k[z // cfg_base.rollout_n].item())
                for key, arr in live:
                    out[key][sid] = out[key].get(sid, 0.0) + float(arr[k, z])
        return out

    if load_influence_from is not None:
        # Skip the influence pass: reuse predicted_per_seed values from a
        # previous run with identical training config (same seeds 1..n_seeds,
        # same baseline trajectories). Used for offset-ablation control runs
        # where the predicted I values are unchanged.
        print(f"\n  ── influence: loading from {load_influence_from} ──",
              flush=True)
        with open(load_influence_from) as _f:
            _prev = _json.load(_f)
        _by_sid = {int(it["state_idx"]): it for it in _prev["items"]}
        for seed_idx in range(n_seeds):
            per_state_adj = {}
            per_state_dir = {}
            per_state_hess = {}
            per_state_if = {}
            for sid in validation_states:
                it = _by_sid.get(int(sid))
                if it is None:
                    raise ValueError(
                        f"load_influence_from JSON missing state_idx={sid}"
                    )
                pps = it["predicted_per_seed"]
                per_state_adj[int(sid)]  = float(pps["adjoint"][seed_idx])
                if "direct" in pps:
                    per_state_dir[int(sid)]  = float(pps["direct"][seed_idx])
                if "hessonly" in pps:
                    per_state_hess[int(sid)] = float(pps["hessonly"][seed_idx])
                if "if" in pps:
                    per_state_if[int(sid)]   = float(pps["if"][seed_idx])
            per_state_scores.append({
                "adj":  per_state_adj,
                "dir":  per_state_dir if per_state_dir else None,
                "hess": per_state_hess if per_state_hess else None,
                "if":   per_state_if if per_state_if else None,
            })
        # No longer need the trained trajectories for influence; can free
        # them here. (Ablation phase below doesn't reuse theta_seq.)
        del per_seed_trajs
        print(f"  ── loaded {n_seeds} per-seed predicted_per_seed arrays "
              f"for {len(validation_states)} states ──", flush=True)
        # Skip the rest of the influence loop entirely.
        per_seed_trajs = None  # rebind to avoid re-deletion below

    for seed_idx in (range(0) if load_influence_from is not None else range(n_seeds)):
        s = seed_list[seed_idx]
        print(f"\n  ── influence seed {s} ({seed_idx + 1}/{n_seeds}) ──")
        history, theta_seq, opt_state = per_seed_trajs[seed_idx]
        cfg_s = dataclasses.replace(cfg_base, seed=s)
        # y for this seed = ∇_θ f at this seed's θ_K. Matches sanity_snr.
        y_s, _ = compute_eval_gradient_heldout(theta_seq[-1], layout, env)
        y_s = y_s.detach()
        # TracIn: per-step y_k = ∇_θ f(θ^(k-1)) = ∇_θ f(theta_seq[k]). One
        # extra eval-grad per step per seed; cheap for RNN scale.
        y_per_step = None
        if compute_tracin:
            y_per_step = torch.stack([
                compute_eval_gradient_heldout(theta_seq[k], layout, env)[0].detach()
                for k in range(cfg_s.n_train_steps)
            ])  # (K, d)
        # per_event_grads at per-step θ_k: only needed when running the full
        # adjoint sweep (adjoint / direct / hess-only). TracIn via the
        # direct_only fast path computes its own JVPs; IF via CG/exact uses
        # per-event grads only at θ_K (computed inside the solver). So when
        # compute_adjoint=False (addon mode), we skip this O(K·B) precompute.
        if compute_adjoint:
            grads_per_step = [
                _compute_per_event_grads_at_theta(
                    theta_seq[k], layout, env, history[k], cfg_s,
                    use_vmap=use_vmap,
                )
                for k in range(cfg_s.n_train_steps)
            ]
        else:
            grads_per_step = None
        scores_tracin_np = None
        scores_dir = None
        scores_adj = None
        if compute_adjoint:
            if compute_direct:
                if compute_tracin:
                    scores_adj_t, scores_dir_t, scores_tracin_t = adjoint_attribution(
                        theta_seq, layout, env, history, cfg_s, opt_state, y_s,
                        per_event_grads=grads_per_step, return_direct=True,
                        y_per_step=y_per_step, use_vmap=use_vmap,
                    )
                    scores_tracin_np = scores_tracin_t.detach().cpu().numpy()
                else:
                    scores_adj_t, scores_dir_t = adjoint_attribution(
                        theta_seq, layout, env, history, cfg_s, opt_state, y_s,
                        per_event_grads=grads_per_step, return_direct=True,
                        use_vmap=use_vmap,
                    )
                scores_dir = scores_dir_t.detach().cpu().numpy()
            else:
                if compute_tracin:
                    scores_adj_t, scores_tracin_t = adjoint_attribution(
                        theta_seq, layout, env, history, cfg_s, opt_state, y_s,
                        per_event_grads=grads_per_step,
                        y_per_step=y_per_step, use_vmap=use_vmap,
                    )
                    scores_tracin_np = scores_tracin_t.detach().cpu().numpy()
                else:
                    scores_adj_t = adjoint_attribution(
                        theta_seq, layout, env, history, cfg_s, opt_state, y_s,
                        per_event_grads=grads_per_step, use_vmap=use_vmap,
                    )
            scores_adj = scores_adj_t.detach().cpu().numpy()
        elif compute_tracin:
            # Addon mode: TracIn via direct_only fast path (one JVP per step).
            # No adjoint sweep, no per-event-grad precompute.
            scores_tracin_t = adjoint_attribution(
                theta_seq, layout, env, history, cfg_s, opt_state, y_s,
                per_event_grads=None,
                direct_only=True, y_per_step=y_per_step, use_vmap=use_vmap,
            )
            scores_tracin_np = scores_tracin_t.detach().cpu().numpy()
        scores_adjx = None
        if compute_exact_onpol:
            scores_adjx = adjoint_attribution(
                theta_seq, layout, env, history, cfg_s, opt_state, y_s,
                per_event_grads=grads_per_step, force_include_fisher=True,
                fisher_mode="exact", use_vmap=use_vmap,
            ).detach().cpu().numpy()
        scores_fullgrp = None
        if compute_fullgroup_onpol:
            scores_fullgrp = adjoint_attribution(
                theta_seq, layout, env, history, cfg_s, opt_state, y_s,
                per_event_grads=grads_per_step, force_include_fisher=True,
                fisher_mode="full_group", use_vmap=use_vmap,
            ).detach().cpu().numpy()
        scores_aug = None
        if aug:
            scores_aug = adjoint_attribution(
                theta_seq, layout, env, history, cfg_s, opt_state, y_s,
                per_event_grads=grads_per_step, force_include_fisher=True,
                fisher_mode="aug", aug=aug, use_vmap=use_vmap,
            ).detach().cpu().numpy()
        scores_hess = None
        if compute_hessonly:
            scores_hess_t = adjoint_attribution(
                theta_seq, layout, env, history, cfg_s, opt_state, y_s,
                per_event_grads=grads_per_step, force_include_fisher=False,
                use_vmap=use_vmap,
            )
            scores_hess = scores_hess_t.detach().cpu().numpy()
        scores_if_np = None
        if compute_if:
            if if_solver == "cg":
                scores_if = compute_influence_function_scores_cg(
                    theta_seq, layout, env, history, cfg_s, y_s,
                    damping=if_damping, cg_iters=cg_iters, cg_tol=cg_tol,
                    verbose=False,
                )
            elif if_solver == "exact":
                scores_if = compute_influence_function_scores(
                    theta_seq, layout, env, history, cfg_s, y_s,
                    damping=if_damping, verbose=False,
                )
            else:
                raise SystemExit(f"unsupported if_solver={if_solver!r}; "
                                 f"use 'cg' or 'exact'")
            scores_if_np = scores_if.detach().cpu().numpy()

        # Per-event scores; _state_sums totals them per state.
        per_seed_events.append({
            "scores": {"adj": scores_adj, "dir": scores_dir, "hess": scores_hess,
                       "if": scores_if_np, "tracin": scores_tracin_np, "adjx": scores_adjx,
                       "fullgrp": scores_fullgrp, "aug": scores_aug},
            "sids": [history[k]["state_idx"] for k in range(K)],
        })

    if load_influence_from is None:
        per_state_scores = [_state_sums(ev) for ev in per_seed_events]

    # Free theta_seq buffers — no longer needed once influence has run.
    if per_seed_trajs is not None:
        del per_seed_trajs

    # Ablation seed list. With ablation_seed_offset > 0, the seed used for
    # each ablation training is shifted by `offset`, while baseline-side
    # quantities (predicted_I, f_baseline) stay at the original seed_list.
    # This breaks the per-(state, seed) rollout-RNG pairing → larger per-seed
    # Δf SE per state, and tests whether the paired_validation result depends
    # on pairing.
    abl_seed_list = [s + ablation_seed_offset for s in seed_list]
    if ablation_seed_offset != 0:
        print(f"\n  [ablation_seed_offset={ablation_seed_offset}] "
              f"ablation seeds shifted: {abl_seed_list[0]}..{abl_seed_list[-1]}",
              flush=True)

    # ── Paired ablations per state: vectorize ablation training over seeds ─
    # When skip_ablation=True we still iterate the states to populate
    # predicted_per_seed (a free copy from per_state_scores), but skip the
    # 320× ablation training pass which dominates wall-clock.
    if skip_ablation:
        print(f"\n  [skip_ablation=True] populating predicted_per_seed from "
              f"influence pass; skipping the 320× single-state ablation "
              f"training pass. delta_f_per_seed will be all-None.", flush=True)
    delta_f_per_state_per_seed = [[None] * n_seeds for _ in validation_states]
    pred_per_state_per_seed = {m: [[None] * n_seeds for _ in validation_states] for m in methods}
    for val_idx, target_sid in enumerate(validation_states):
        do_gt = not skip_ablation and (gt_set is None or int(target_sid) in gt_set)
        if do_gt:
            cfg_abl = dataclasses.replace(
                train_cfg, seed=base_seed,
                ablate_state_idxs=frozenset([int(target_sid)]),
            )
            if use_seed_vec:
                theta_final_stack = train_seeds(
                    env, theta_init, layout, cfg_abl,
                    n_seeds=n_seeds, train_seeds_list=abl_seed_list,
                    record_full=False,
                )                                                # (N, d)
                f_abl_per_seed = _compute_f_per_seed_stack(
                    theta_final_stack, layout, env,
                ).detach().cpu().numpy().tolist()
            else:
                f_abl_per_seed = []
                for s in abl_seed_list:
                    cfg_s = dataclasses.replace(cfg_abl, seed=s)
                    _, theta_seq_abl, _ = train(env, theta_init, layout, cfg_s)
                    f_abl_per_seed.append(float(
                        compute_eval_gradient_heldout(theta_seq_abl[-1], layout, env)[1]
                    ))

        for seed_idx in range(n_seeds):
            if do_gt:
                delta_f = f_abl_per_seed[seed_idx] - f_baseline_per_seed[seed_idx]
                delta_f_per_state_per_seed[val_idx][seed_idx] = delta_f
            psc = per_state_scores[seed_idx]
            if psc.get("adj") is not None:
                pred_per_state_per_seed["adjoint"][val_idx][seed_idx] = \
                    psc["adj"].get(int(target_sid), 0.0)
            if psc["dir"] is not None:
                pred_per_state_per_seed["direct"][val_idx][seed_idx] = \
                    psc["dir"].get(int(target_sid), 0.0)
            if psc["hess"] is not None:
                pred_per_state_per_seed["hessonly"][val_idx][seed_idx] = \
                    psc["hess"].get(int(target_sid), 0.0)
            if psc["if"] is not None:
                pred_per_state_per_seed["if"][val_idx][seed_idx] = \
                    psc["if"].get(int(target_sid), 0.0)
            if psc.get("tracin") is not None:
                pred_per_state_per_seed["tracin"][val_idx][seed_idx] = \
                    psc["tracin"].get(int(target_sid), 0.0)
            if psc.get("adjx") is not None:
                pred_per_state_per_seed["adjoint_exact"][val_idx][seed_idx] = \
                    psc["adjx"].get(int(target_sid), 0.0)
            if psc.get("fullgrp") is not None:
                pred_per_state_per_seed["adjoint_fullgroup"][val_idx][seed_idx] = \
                    psc["fullgrp"].get(int(target_sid), 0.0)
            if psc.get("aug") is not None:
                pred_per_state_per_seed["adjoint_aug"][val_idx][seed_idx] = \
                    psc["aug"].get(int(target_sid), 0.0)
        if do_gt:
            mean_df = float(_np.mean(delta_f_per_state_per_seed[val_idx]))
            mean_iadj_str = ""
            if compute_adjoint:
                mean_iadj = float(_np.mean([
                    per_state_scores[s]["adj"].get(int(target_sid), 0.0)
                    for s in range(n_seeds)
                ]))
                mean_iadj_str = f"  ⟨I_adj⟩={mean_iadj:+.4e}"
            print(f"  state {target_sid:>3d} ({val_idx + 1}/{n_val}): "
                  f"⟨Δf⟩={mean_df:+.4e}{mean_iadj_str}")

    # ── Save JSON ────────────────────────────────────────────────────────
    items = []
    for i, sid in enumerate(validation_states):
        items.append({
            "state_idx": int(sid),
            "delta_f_per_seed": delta_f_per_state_per_seed[i],
            "predicted_per_seed": {
                m: pred_per_state_per_seed[m][i] for m in methods
            },
        })
    tag = (f"K{train_cfg.n_train_steps}_H{env_cfg.horizon}_A{env_cfg.n_actions}_"
           f"lr{train_cfg.lr}_r{train_cfg.rollout_n}_n{n_seeds}seeds_"
           f"nval{n_val}")
    out_path = _os.path.join(out_dir, f"paired_validation_{tag}.json")
    config = {
        "K": train_cfg.n_train_steps, "H": env_cfg.horizon,
        "A": env_cfg.n_actions, "lr": train_cfg.lr,
        "rollout_n": train_cfg.rollout_n,
        "n_batches": train_cfg.n_batches,
        "optimizer": train_cfg.optimizer,
        "n_seeds": n_seeds, "base_seed": base_seed,
        "init_seed": init_seed,
        "state_seed": train_cfg.state_seed,
        "y_seed": y_seed,
        "methods": methods,
        "if_solver": if_solver if compute_if else None,
        "if_damping": if_damping if compute_if else None,
        "seed_vectorize": bool(use_seed_vec),
        # Per-seed reweighting metadata (set when paired_validation was
        # run with --paired_validation_per_seed_intervention so the
        # baseline policy was 1st-pass reweighted; otherwise None).
        "per_seed_baseline_reweighting": per_seed_interv_meta,
    }
    if train_cfg.adv_std_norm:
        config["adv_std_norm"] = True
    if train_cfg.lora_rank:
        config["lora"] = {"rank": train_cfg.lora_rank, "alpha": train_cfg.lora_alpha,
                          "targets": train_cfg.lora_targets, "init_seed": train_cfg.lora_init_seed}
    if aug:
        config["aug_schedule"], config["aug_seed"] = aug["schedule_str"], aug["seed"]
    if gt_set is not None:
        config["gt_states"] = sorted(gt_set)
        config["n_states"] = env_cfg.n_states
        config["n_states_base"] = env_cfg.n_states_base
    with open(out_path, "w") as f:
        _json.dump({
            "config": config,
            "f_baseline_per_seed": f_baseline_per_seed,
            "validation_states": validation_states,
            "items": items,
        }, f, indent=2)
    print(f"\n[paired_validation] saved {len(items)} states × {n_seeds} seeds "
          f"→ {out_path}")
    return out_path


def compute_influence_function_scores(theta_seq, layout, env, history, train_cfg, y,
                                       damping: float = 1e-4, verbose: bool = False):
    """Koh-Liang influence function scores at θ_K, with EXACT Hessian inversion.

    For each training event (k, z):
        IF(k, z) = (A_k(z) / T_total) · y^T (H + λI)^{-1} ∇log π(τ_z; θ_K)

    where H = ∇²_θ L_train(θ_K) is the (d × d) empirical Hessian of the
    training loss at the FINAL parameters (L_train = -(1/T_total) Σ A_k(z)
    log π(τ_z; θ)). Per-event gradients are evaluated at θ_K (classic IF
    assumes the model is at the optimum), not at the per-step θ_k.

    Materializes the full Hessian via torch.func.hessian (one batched
    Jacobian-of-Jacobian) — feasible at our d ~ 500-2000.

    Returns: (K, B) torch tensor of per-event IF scores.
    """
    theta_K = theta_seq[-1].detach().clone()
    K = train_cfg.n_train_steps
    B = train_cfg.state_batch_size * train_cfg.rollout_n
    H_horizon = env.cfg.horizon
    total_tokens = K * B * H_horizon
    d = theta_K.numel()
    dtype = theta_K.dtype

    # Precompute (x, actions, advantages) per step at θ_K
    x_batches, action_batches, adv_batches = [], [], []
    for k in range(K):
        h = history[k]
        x_batches.append(env.x[h["state_idx"]].repeat_interleave(train_cfg.rollout_n, dim=0))
        action_batches.append(h["actions"])
        adv_batches.append(h["advantages"].to(dtype))
    mask_kw = _mask_kwargs(env.cfg)

    def L_train(theta_):
        """Training loss as a scalar function of theta. Sum over all (k, z)."""
        total = theta_.new_zeros(())
        for k in range(K):
            lps = rnn_log_pi_batched(theta_, layout, x_batches[k],
                                      action_batches[k], **mask_kw)
            total = total + (-(adv_batches[k] * lps).sum() / total_tokens)
        return total

    # Compute full Hessian H ∈ R^{d×d} at θ_K
    if verbose:
        print(f"  [IF] computing exact Hessian (d={d})...")
    from torch.func import hessian as _hessian
    H = _hessian(L_train)(theta_K)
    if verbose:
        eigmin = float(torch.linalg.eigvalsh(H + damping * torch.eye(d, dtype=dtype)).min())
        print(f"  [IF] Hessian computed, shape={tuple(H.shape)}, "
              f"min eigenvalue (after damping {damping}) = {eigmin:.4e}")

    # Solve (H + λI) z = y exactly
    H_reg = H + damping * torch.eye(d, dtype=dtype)
    z = torch.linalg.solve(H_reg, y.to(dtype))

    # Per-event scores: (A_z / T_total) · g_z(θ_K) · z
    scores = torch.zeros(K, B, dtype=dtype)
    for k in range(K):
        g_kz = _compute_per_event_grads_at_theta(
            theta_K, layout, env, history[k], train_cfg)        # (B, d)
        scores[k] = (adv_batches[k] / total_tokens) * (g_kz @ z)
    return scores


def compute_influence_function_scores_cg(theta_seq, layout, env, history, train_cfg, y,
                                          damping: float = 1e-4,
                                          cg_iters: int = 200,
                                          cg_tol: float = 1e-6,
                                          verbose: bool = False):
    """Koh-Liang IF with conjugate-gradient inverse-Hessian-vector product.

    Solves (H + λI) z = y via CG (Hestenes-Stiefel) using only HVPs.
    Better convergence on ill-conditioned Hessians than LiSSA: O(√κ) iters
    vs O(κ) for LiSSA. Same per-iter cost (one HVP).

    CG requires (H + λI) to be SPD. If H has eigenvalues below -λ, CG can
    break down (pAp ≤ 0). The function aborts in that case and returns
    the iterate so far (truncated CG / Lanczos-type approximation).

    Returns: (K, B) tensor of per-event IF scores.
    """
    theta_K = theta_seq[-1].detach().clone()
    K = train_cfg.n_train_steps
    B = train_cfg.state_batch_size * train_cfg.rollout_n
    H_horizon = env.cfg.horizon
    total_tokens = K * B * H_horizon
    dtype = theta_K.dtype

    x_batches, action_batches, adv_batches = [], [], []
    for k in range(K):
        h = history[k]
        x_batches.append(env.x[h["state_idx"]].repeat_interleave(train_cfg.rollout_n, dim=0))
        action_batches.append(h["actions"])
        adv_batches.append(h["advantages"].to(dtype))
    mask_kw = _mask_kwargs(env.cfg)

    def L_train_at(theta_):
        total = theta_.new_zeros(())
        for k in range(K):
            lps = rnn_log_pi_batched(theta_, layout, x_batches[k],
                                      action_batches[k], **mask_kw)
            total = total + (-(adv_batches[k] * lps).sum() / total_tokens)
        return total

    def hvp(v):
        theta_var = theta_K.detach().clone().requires_grad_(True)
        loss = L_train_at(theta_var)
        g = torch.autograd.grad(loss, theta_var, create_graph=True)[0]
        gv = (g * v).sum()
        Hv, = torch.autograd.grad(gv, theta_var)
        return Hv.detach()

    def Av(v):  # apply (H + λI)
        return hvp(v) + damping * v

    if verbose:
        print(f"  [CG] T={cg_iters}, tol={cg_tol}, λ={damping}, d={theta_K.numel()}")

    # Conjugate gradient (Hestenes-Stiefel) on (H+λI) z = y.
    y_dt = y.to(dtype)
    z = torch.zeros_like(y_dt)
    r = y_dt.clone()                 # r0 = y - (H+λI)·0 = y
    p = r.clone()
    rTr = (r * r).sum()
    init_rnorm = rTr.sqrt().item()

    for i in range(cg_iters):
        Ap = Av(p)
        pAp = (p * Ap).sum()
        if pAp.item() <= 0:
            if verbose:
                print(f"  [CG] iter {i+1}: pAp={pAp.item():.4e} ≤ 0; "
                      "operator indefinite, stopping (truncated).")
            break
        alpha = (rTr / pAp).item()
        z = z + alpha * p
        r = r - alpha * Ap
        rTr_new = (r * r).sum()
        rnorm = rTr_new.sqrt().item()
        if verbose and ((i + 1) % 10 == 0 or i == 0):
            print(f"  [CG] iter {i+1}/{cg_iters}: ||r||={rnorm:.4e} "
                  f"(rel {rnorm/init_rnorm:.4e})")
        if rnorm / init_rnorm < cg_tol:
            if verbose:
                print(f"  [CG] converged at iter {i+1}: rel ||r|| < {cg_tol}")
            break
        beta = (rTr_new / rTr).item()
        p = r + beta * p
        rTr = rTr_new

    # Per-event scores
    scores = torch.zeros(K, B, dtype=dtype)
    for k in range(K):
        g_kz = _compute_per_event_grads_at_theta(
            theta_K, layout, env, history[k], train_cfg)
        scores[k] = (adv_batches[k] / total_tokens) * (g_kz @ z)
    return scores

