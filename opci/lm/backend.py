"""The sweep's backend over StepWorkers: in this process (CPU or one device; tests) or one spawned process per GPU,
with flat d-vectors crossing through shared memory allocated once."""

import numpy as np
import torch

from .worker import StepWorker, worker_main


class LMBackend:
    """n_gpus >= 1: one worker process per GPU. devices=[...]: workers in this process on those devices (e.g. ["cpu"]).
    n_slots: sweeps per step pass (joint sweeps share each event's forward and first backward)."""

    def __init__(self, config, checkpoint_dir, history, *, fresh=None, n_gpus=1, devices=None, mode="recompute",
                 batch_size=2, hvp_batch_size=1, n_slots=1, dtype=torch.float32, checkpoints=None, log=print):
        self.history, self.K, self.log = history, len(history), log
        self.max_sweeps = S = max(int(n_slots), 1)
        self.mode = mode
        self.inproc = devices is not None
        self.dtype = dtype if self.inproc else torch.float32
        if self.inproc:
            self.workers = [StepWorker(config, checkpoint_dir, history, fresh, g, len(devices), dev, mode=mode,
                                       batch_size=batch_size, hvp_batch_size=hvp_batch_size, dtype=dtype,
                                       checkpoints=checkpoints) for g, dev in enumerate(devices)]
            self.n = len(self.workers)
            self.d = self.workers[0].d
            self.buf_alphas = [torch.zeros(self.d, dtype=dtype) for _ in range(S)]
            self.buf_dirs = [torch.zeros(self.d, dtype=dtype) for _ in range(S)]
        else:
            import torch.multiprocessing as mp
            self.n = int(n_gpus)
            d = _lora_dim(config)
            self.d = d
            self.buf_alphas = [torch.zeros(d, dtype=torch.float32).share_memory_() for _ in range(S)]
            self.buf_dirs = [torch.zeros(d, dtype=torch.float32).share_memory_() for _ in range(S)]
            self.outs = [[torch.zeros(d, dtype=torch.float32).share_memory_() for _ in range(S)] for _ in range(self.n)]
            opts = {"mode": mode, "batch_size": int(batch_size), "hvp_batch_size": int(hvp_batch_size)}
            ctx = mp.get_context("spawn")
            self.task_qs = [ctx.Queue() for _ in range(self.n)]
            self.result_q = ctx.Queue()
            self.procs = []
            for g in range(self.n):
                p = ctx.Process(target=worker_main, args=(g, self.n, config, checkpoint_dir, history, fresh or {},
                                                          self.task_qs[g], self.result_q, self.buf_alphas,
                                                          self.buf_dirs, self.outs[g], opts))
                p.start()
                self.procs.append(p)
            dims = set(self._gather("ready", None))
            if dims != {d}:
                self.close()
                raise RuntimeError(f"workers' trainable dimension {dims} != expected {d}")
        log(f"  [backend] {self.n} worker(s) ({'in process' if self.inproc else 'one process per GPU'}), "
            f"mode {mode}, d={self.d:,}, {S} slot(s)")

    # -- protocol -------------------------------------------------------------------------------------------------
    def _gather(self, kind, k):
        res, errors = [], []
        for _ in range(self.n):
            item = self.result_q.get()
            if item[0] == "error":
                errors.append(item)
            elif item[0] != kind or (k is not None and item[2] != k):
                errors.append(("error", item[1], k, f"protocol: got {item[:3]} while waiting for {kind} {k}"))
            else:
                res.append((item[1], item[3]))
        if errors:
            for e in errors:
                self.log(f"  [backend] worker {e[1]} failed: {e[3]}")
            raise RuntimeError(f"{len(errors)} worker(s) failed")
        return [r for _, r in sorted(res, key=lambda x: x[0])]

    def _send(self, task):
        for q in self.task_qs:
            q.put(task)

    def _sum(self, parts):
        tot = parts[0].clone()
        for p in parts[1:]:
            tot.add_(p)
        return tot

    # -- the sweep's interface ----------------------------------------------------------------------------------
    def lr(self, k):
        lr = self.history[k].get("learning_rate")
        if lr is None:
            raise ValueError(f"step {k}: no logged learning_rate in the rollouts")
        return float(lr)

    def T(self, k):
        return float(max(self.history[k]["total_response_tokens"], 1))

    def advantages(self, k):
        return np.asarray(self.history[k]["advantages"], dtype=np.float64)

    def alpha_buffers(self, slot):
        return self.buf_alphas[slot], self.buf_dirs[slot]

    def build_cache(self):
        if self.mode != "cached":
            return None
        if self.inproc:
            return [w.build_cache() for w in self.workers]
        self._send(("cache", -1))
        return self._gather("cache", -1)

    def batch_grad(self, k):
        if self.inproc:
            return self._sum([w.batch_grad(k).cpu() for w in self.workers])
        self._send(("grad", k))
        self._gather("grad", k)
        return self._sum([o[0] for o in self.outs])

    def step_pass_multi(self, k, items, need_Z):
        """items: (alpha, alpha_dir, onpol, slot) -> per item (dots, dots_dir, Z)."""
        slots = [it[3] for it in items]
        if len(set(slots)) != len(slots) or not all(0 <= s < self.max_sweeps for s in slots):
            raise ValueError(f"sweep slots {slots}: must be distinct and < {self.max_sweeps}")
        for alpha, alpha_dir, _, s in items:
            if alpha.data_ptr() != self.buf_alphas[s].data_ptr():
                self.buf_alphas[s].copy_(alpha.to(self.buf_alphas[s].dtype))
            if alpha_dir is not None and alpha_dir.data_ptr() != self.buf_dirs[s].data_ptr():
                self.buf_dirs[s].copy_(alpha_dir.to(self.buf_dirs[s].dtype))
        specs = [(s, onpol, alpha_dir is not None) for _, alpha_dir, onpol, s in items]
        if self.inproc:
            res, zparts = [], []
            for w in self.workers:
                alphas = [self.buf_alphas[s].to(w.device) for s, _, _ in specs]
                dirs = [self.buf_dirs[s].to(w.device) if hd else None for s, _, hd in specs]
                idx, d1, d2, Zs = w.step_pass(k, alphas, dirs, [o for _, o, _ in specs], need_Z)
                res.append((idx, d1, d2))
                zparts.append([Z.cpu() if Z is not None else None for Z in Zs])
        else:
            self._send(("pass", k, bool(need_Z), specs))
            res = self._gather("pass", k)
        N = len(self.history[k]["advantages"])
        out = []
        for i, (_, alpha_dir, _, s) in enumerate(items):
            dots = np.zeros(N)
            dots_dir = np.zeros(N) if alpha_dir is not None else None
            for idx, d1, d2 in res:
                dots[idx] = d1[i]
                if dots_dir is not None:
                    dots_dir[idx] = d2[i]
            if not need_Z:
                Z = None
            elif self.inproc:
                Z = self._sum([zp[i] for zp in zparts])
            else:
                Z = self._sum([o[s] for o in self.outs])
            out.append((dots, dots_dir, Z))
        return out

    # -- second order -------------------------------------------------------------------------------------------
    def hp_multi(self, k, vecs):
        """(H + Pi)^(k) x for each x in vecs (the realised batch's estimator), in chunks of max_sweeps."""
        out = []
        for i0 in range(0, len(vecs), self.max_sweeps):
            chunk = vecs[i0:i0 + self.max_sweeps]
            res = self.step_pass_multi(k, [(x, None, "realized", s) for s, x in enumerate(chunk)], True)
            out += [Z for _, _, Z in res]
        return out

    def event_grad(self, k, z):
        if self.inproc:
            gs = [w.event_grad(k, z) for w in self.workers]
            g = [x for x in gs if x is not None]
            return g[0].cpu()
        self._send(("event_grad", k, int(z)))
        owner = [i for i, has in enumerate(self._gather("event_grad", k)) if has]
        return self.outs[owner[0]][0].clone()

    def curvature(self, k, c, hs, scale=1.0):
        """Algorithm 3's q for each vector in hs, summed over step k's events (chunks of max_sweeps - 1 vectors)."""
        if self.max_sweeps < 2:
            raise ValueError("curvature needs at least 2 slots")
        out = []
        for i0 in range(0, len(hs), self.max_sweeps - 1):
            chunk = hs[i0:i0 + self.max_sweeps - 1]
            if self.inproc:
                parts = [w.curvature(k, c.to(w.device, w.dtype), [h.to(w.device, w.dtype) for h in chunk], scale)
                         for w in self.workers]
            else:
                self.buf_alphas[0].copy_(c)
                for s, h in enumerate(chunk, start=1):
                    self.buf_alphas[s].copy_(h)
                self._send(("curv", k, len(chunk), float(scale)))
                parts = self._gather("curv", k)
            out.append(np.sum(parts, axis=0))
        return np.concatenate(out) if out else np.zeros(0)

    def close(self):
        if self.inproc:
            return
        self._send(None)
        for p in self.procs:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()


def _lora_dim(config):
    """Number of LoRA parameters of the run's model (from a weightless model)."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(config["model_id"], trust_remote_code=True)
    with torch.device("meta"):
        base = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    model = get_peft_model(base, LoraConfig(r=config["lora_r"], lora_alpha=config["lora_alpha"],
                                            target_modules=config["lora_target_modules"], lora_dropout=0.0,
                                            bias="none", task_type="CAUSAL_LM"))
    return sum(p.numel() for n, p in model.named_parameters() if "lora_" in n and p.requires_grad)
