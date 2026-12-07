# Training runs of the paper (verl settings)

Both language-model setups train Qwen3-0.6B with LoRA under GRPO in verl, patched with
`verl_patch/0001-attribution-outputs.patch` so that every step's rollouts and LoRA adapter are saved. The settings below
are the ones the attribution relies on; anything not listed is verl's default.

| setting | algorithmic tasks (Table 1) | GSM8K (Table 2) |
|---|---|---|
| `algorithm.adv_estimator` | grpo | grpo |
| `algorithm.norm_adv_by_std_in_grpo` | False | True |
| `data.train_batch_size` (prompts per step) | 32 | 16 |
| `actor_rollout_ref.rollout.n` | 8 | 8 |
| `data.max_prompt_length` / `max_response_length` | 512 / 1024 | 512 / 1024 |
| `data.shuffle` | False | False |
| `data.apply_chat_template_kwargs` | `{enable_thinking: False}` | `{}` |
| `actor_rollout_ref.model.lora_rank` / `lora_alpha` | 8 / 16 | 8 / 16 |
| `actor_rollout_ref.model.target_modules` | q, k, v, o_proj | q, k, v, o_proj |
| `actor_rollout_ref.actor.optim.optimizer` | AdamW | SGD |
| `actor_rollout_ref.actor.optim.lr` | 1e-5 | 0.1 |
| `actor_rollout_ref.actor.optim.weight_decay` | 0 | 0 |
| `actor_rollout_ref.actor.optim.lr_warmup_steps_ratio` | 0.1 | 0 |
| `actor_rollout_ref.actor.optim.lr_scheduler_type` / `min_lr_ratio` | cosine / 0.001 | cosine / 0.001 |
| `actor_rollout_ref.actor.grad_clip` | none (1e30) | 1.0 |
| `actor_rollout_ref.actor.ppo_mini_batch_size` | 32 (= batch: one update per step) | 16 |
| `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu` | 4 | 4 |
| `actor_rollout_ref.actor.ppo_epochs` | 1 | 1 |
| `actor_rollout_ref.actor.loss_agg_mode` | token-mean | token-mean |
| `actor_rollout_ref.actor.use_kl_loss` / `entropy_coeff` | False / 0 | False / 0 |
| `actor_rollout_ref.actor.use_dynamic_bsz`, `shuffle` | False, False | False, False |
| `actor_rollout_ref.rollout.temperature` / `top_p` / `top_k` | 1.0 / 1 / -1 | 1.0 / 1 / -1 |
| `trainer.n_gpus_per_node` / `nnodes` | 2 / 1 | 2 / 1 |
| `trainer.total_training_steps` (one epoch) | 100 | 200 |
| `trainer.save_freq` / `lora_only_checkpoint` | 1 / True | 1 / True |
| `trainer.balance_batch` | False | False |
| `trainer.rollout_data_dir` | `<root>/rollouts/<run>` | `<root>/rollouts/<run>` |

The attribution reproduces verl's per-event loss weights for this configuration (each micro-batch's loss averaged over
its own response tokens, micro-batches averaged, ranks averaged; `opci/verl_io.py`), and refuses configurations it
cannot reproduce (dynamic batch sizes, several PPO epochs or mini-batches, batch balancing, actor shuffling, non-vanilla
policy losses).
