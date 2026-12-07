"""The policy for attribution: the base model in fp32 with the run's LoRA adapter, and per-sequence log-probs."""

import os

import torch


def load_policy(config, device, dtype=torch.float32):
    """(PEFT model, tokenizer, [(name, param)]) with the LoRA parameters in flat-vector order. Derivatives need fp32
    (bf16 gives large variance in the metric gradient and re-enables fused attention kernels without double
    backward); dtype=float64 is for the exactness tests."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if int(config.get("lora_r") or 0) <= 0:
        raise NotImplementedError("this release reads LoRA runs; README.md (Notes) describes the changes for full "
                                  "fine-tuning")
    tok = AutoTokenizer.from_pretrained(config["model_id"], trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # OPCI_ATTN_IMPL=eager for CPU (its fused attention kernel has no double backward); default = transformers'
    kw = {"attn_implementation": os.environ["OPCI_ATTN_IMPL"]} if os.environ.get("OPCI_ATTN_IMPL") else {}
    base = AutoModelForCausalLM.from_pretrained(config["model_id"], torch_dtype=dtype, trust_remote_code=True,
                                                device_map=device, **kw)
    model = get_peft_model(base, LoraConfig(r=config["lora_r"], lora_alpha=config["lora_alpha"],
                                            target_modules=config["lora_target_modules"], lora_dropout=0.0,
                                            bias="none", task_type="CAUSAL_LM"))
    model.eval()
    bad = {n: str(p.dtype) for n, p in model.named_parameters() if p.dtype != dtype}
    assert not bad, f"attribution model must be {dtype}; e.g. {next(iter(bad.items()))}"
    named = [(n, p) for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]
    return model, tok, named


def set_lora_state(model, state, device=None):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in state:
                p.copy_(state[n].to(p.device if device is None else device))


def pad_and_batch(token_ids_list, pad_token_id, device):
    """Left-pad sequences; returns (input_ids, attention_mask)."""
    max_len = max(len(ids) for ids in token_ids_list)
    ids, masks = [], []
    for s in token_ids_list:
        pad = max_len - len(s)
        ids.append(torch.cat([torch.full((pad,), pad_token_id, dtype=torch.long), torch.tensor(s, dtype=torch.long)]))
        masks.append(torch.cat([torch.zeros(pad, dtype=torch.long), torch.ones(len(s), dtype=torch.long)]))
    return torch.stack(ids).to(device), torch.stack(masks).to(device)


def forward_log_probs(model, input_ids, attention_mask, prompt_lengths, response_lengths):
    """Per-sequence response log-probs sum_t log pi(a_t | h_t), each a scalar with a graph to the parameters."""
    logits = model(input_ids, attention_mask=attention_mask).logits
    shifted = logits[:, :-1, :]
    target = shifted.gather(2, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    tok_lp = target - torch.logsumexp(shifted, dim=-1)          # gather first: no [B, T, V] log-softmax
    n, L = input_ids.shape
    mask = torch.zeros_like(tok_lp)
    for i in range(n):
        start = L - (prompt_lengths[i] + response_lengths[i]) + prompt_lengths[i]
        mask[i, start - 1:start - 1 + response_lengths[i]] = 1.0
    masked = tok_lp * mask
    return [masked[i].sum() for i in range(n)]


def lp_fn(model, pad_id, seqs, plens, rlens, device):
    def fn():
        ids, mask = pad_and_batch(seqs, pad_id, device)
        return torch.stack(forward_log_probs(model, ids, mask, plens, rlens))
    return fn


def micro_batches(model, pad_id, src, entries, size, device):
    """src: dict(token_ids, prompt_lengths, response_lengths); entries: (event index, out, h, f) ->
    [(lp_fn, [(position, out, h, f)])] in chunks of `size` events."""
    out = []
    for i0 in range(0, len(entries), size):
        ch = entries[i0:i0 + size]
        idx = [e[0] for e in ch]
        fn = lp_fn(model, pad_id, [src["token_ids"][i] for i in idx], [src["prompt_lengths"][i] for i in idx],
                   [src["response_lengths"][i] for i in idx], device)
        out.append((fn, [(j, e[1], e[2], e[3]) for j, e in enumerate(ch)]))
    return out
