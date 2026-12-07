# opci: on-policy counterfactual influence

Code for *On-Policy Counterfactual Influence*: per-event influence scores for RL finetuning of language models with
GRPO in [verl](https://github.com/volcengine/verl), for the methods compared in the paper, and the paper's linear-MDP
experiments (`mdp/`, see below):

| method | Jacobian of each later step | output key |
|---|---|---|
| **OnPol** (ours) | `I - eta (H + Pi)` on the run's own batch | `onpol/` `influence` |
| **augOnPol** | as OnPol, with `Pi` averaged over the realised batch and fresh replicate batches | `augonpol/` `influence` |
| **OffPol** | `I - eta H` (`Pi = 0`) | `offpol/` `influence` |
| **Direct** | `I` (`H = Pi = 0`) | every output's `influence_direct` |

The training optimiser enters exactly: SGD or AdamW (bias correction, decoupled weight decay, the logged per-step
learning rate) with gradient clipping, and verl's per-micro-batch token weighting of the loss. Second-order influences
of sampled events (Algorithms 2 and 3) serve as a check of the first-order approximation.

## Install

```bash
pip install -e .            # attribution
pip install -e .[sampling]  # + vLLM: the metric gradient and augOnPol's fresh rollouts
```

## Pipeline

**1. Train** with verl patched by `verl_patch/0001-attribution-outputs.patch` (applies to verl `deec5d02`), which dumps
every step's rollouts with token ids, advantages and the learning rate, and saves the LoRA adapter before training and
after every step. The paper's settings are in `configs/README.md`. Outputs under one root:

```
<root>/hydra/<run>/.hydra/config.yaml
<root>/rollouts/<run>/{1..K}.jsonl
<root>/checkpoints/<run>/global_step_{0..K}/actor/lora_adapter/adapter_model.safetensors
```

**2. Metric gradient** `y = grad f(theta_K)`, with `f` the expected reward on evaluation prompts (M samples per prompt,
leave-one-out advantages):

```bash
opci metric-grad --root R --run RUN --step 100 --data test.parquet --env rlve --out y.pt --n_gpus 2
```

**3. Influences** of every training event:

```bash
opci attribute --root R --run RUN --y y.pt --out scores/ --methods onpol,offpol,augonpol --n_gpus 2
```

Methods listed together share one backward sweep (`;` separates sweeps run one after another). `--mode recompute`
(default) computes every per-event gradient when it is needed; `--mode cached` first computes and stores all of them
in host memory (fp16 unit vector and fp32 norm per event: about `2 K B d` bytes), then reads them during the sweep.
augOnPol samples fresh rollouts at the scheduled steps (`--paug_schedule 13:8,25:4,38:2`: 8 replicate batches per step
for steps 0-12, 4 for 13-24, 2 for 25-37), saves them beside the outputs and reuses them on reruns.

**4. Second-order check** (OnPol) on a sample of events, e.g. 5 events at each of 8 steps:

```bash
opci second-order --root R --run RUN --y y.pt --out so.json --sample 5:5,25,50,75,100,125,150,175 --n_gpus 8
```

`abs_ratio = |I_2| / |I_1|` well below 1 supports the first-order approximation at that step (it can only falsify it).

## Linear MDP (Section 5.1)

`mdp/` holds the linear-MDP experiments (CPU only): a linear contextual MDP with an RNN policy trained by GRPO
(AdamW, cosine schedule, clipping), vectorised over training seeds, with OnPol, OffPol, Direct, TracIn and IF scores.

```bash
python -m mdp.run validate --train_seed 1 --n_seeds 128 --out runs/seeds_1_128      # one shard of Figure 3
python -m mdp.run intervene --picks runs/seeds_1_128/paired_validation_*.json \
    --method adjoint --alpha 0.5 --train_seed 1 --n_seeds 128 --out runs/rw            # one run of Figure 4
bash mdp/figure3.sh runs/fig3            # all 8 shards (1024 seeds), merged and plotted
bash mdp/figure4.sh runs/fig3 runs/fig4  # 5 methods x (9 values of K + 30 strengths) per shard, plotted
```

`validate` trains the seeds, scores every training event, and retrains each seed once per training state with that
state's advantages zeroed (paired: same seed and rollout random numbers), giving the per-state ablation effects the
influences are compared with. A shard of 128 seeds takes about 15 hours on 8 cores; the
interventions take minutes to an hour per run, so `figure4.sh` is best dispatched to a cluster. The plots need a LaTeX
installation (matplotlib's usetex).

## Outputs

`<out>/<method>/attribution_results.json`: one entry per event with `step` (0-based), `idx` (row of the step's rollout
file), `reward`, `advantage`, `influence` (positive = the event helped `f`), `influence_direct`, and
`verl_weight_factor`; `meta.json` holds the settings, clip ratios and timings.

## Tests

```bash
PYTHONPATH=. python tests/test_first_order.py    # every method vs exact autograd through the training replay
PYTHONPATH=. python tests/test_second_order.py   # Algorithms 2 and 3 vs exact second derivatives
```

Both build a tiny verl-format run (2-layer Qwen3-architecture model, LoRA, SGD or AdamW with weight decay, with and
without clipping) and compare against autograd through a float64 replay of its training: the recompute mode agrees to
about 1e-13, the cached mode to its fp16 storage (about 1e-3), and second-order influences to about 1e-13.

## Notes

- Attribution needs fp32 derivatives; per-event Hessian-vector products run one event at a time
  (`--hvp_batch_size 1`), since fused attention kernels lack double backward.
- This release reads LoRA runs (the paper's setting). Nothing in the method or the sweep depends on LoRA: `theta` is
  whatever the run trains, and the sweep only handles flat vectors of its dimension. Extending to full fine-tuning
  touches the model I/O only:
  1. **Training:** save each step's fp32 master weights (`actor.checkpoint.save_contents=[hf_model]`, giving
     `global_step_k/actor/huggingface/model*.safetensors`).
  2. **`opci/lm/model.py` `load_policy`:** load the plain fp32 model and return the trained parameters (all of them,
     minus any the run froze; tied weights once) in `named_parameters` order.
  3. **`opci/lm/worker.py` `_apply`:** load step k's weights into that model instead of setting the LoRA tensors
     (keep a few steps in an LRU cache; the tied `lm_head` copy can be skipped). Evaluate at the weights training
     actually ran: verl's FSDP mixed precision and vLLM compute with the bf16-rounded master weights, which differ
     from the fp32 master once small updates fall below the bf16 spacing.
  4. **`opci/lm/backend.py` `_lora_dim`:** count the trained parameters.
  5. **Optimiser state:** AdamW's moments for every step no longer fit in host memory, so build the
     `sweep.Prepass` with `segment` (e.g. 5) and `spill_dir`: it checkpoints `(m, v)` every `segment` steps on disk
     and recomputes one segment's batch gradients at a time during the sweep (about 3 x segment x d floats of RAM).
  6. **Sampling (`opci/lm/fresh.py`, `opci/lm/metric.py`):** load step k's weights into vLLM directly instead of a
     LoRA adapter.

  The exactness tests carry over by training every parameter of the tiny model. Second-order influences stay at LoRA
  scale: Algorithm 3 keeps every step's moments and adjoint vectors (about 4 K d floats).
- The verl configuration must keep one update per step (`ppo_mini_batch_size = train_batch_size`, one PPO epoch) with
  fixed micro-batches (no dynamic batch size, no batch balancing or shuffling); `opci` checks this.
