"""Cheap interaction proxies, to be compared against measured interactions (E5).

* LoRA-delta cosine between trained single-trait adapters (merge.delta_cosines).
* Gradient cosine at initialisation: gradient of each trait's SFT loss w.r.t. the LoRA B matrices
  (B=0 at init so A-gradients vanish; B-gradients are informative). The LoRA init is identical
  across traits because it is seeded.
"""
from __future__ import annotations

import json
import os


def grad_cosine_matrix(model_name: str, data_dir: str, traits: list[str], seed: int = 0,
                       n_batches: int = 8, batch_size: int = 8, max_len: int = 640) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from cforge import config as C
    from cforge.train.runner import tokenize_example

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).cuda()
    hp = C.TRAIN_HPARAMS
    model = get_peft_model(model, LoraConfig(r=hp["lora_r"], lora_alpha=hp["lora_alpha"], lora_dropout=0.0,
                                             target_modules=hp["target_modules"], task_type="CAUSAL_LM"))
    params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n]
    grads = {}
    for t in traits:
        rows = [json.loads(l) for l in open(os.path.join(data_dir, f"train_{t}.jsonl"))]
        exs = [tokenize_example(tok, r["messages"], max_len) for r in rows[: n_batches * batch_size]]
        for p in params:
            p.grad = None
        for k in range(0, len(exs), batch_size):
            chunk = exs[k:k + batch_size]
            L = max(len(e[0]) for e in chunk)
            ids = torch.tensor([e[0] + [tok.pad_token_id] * (L - len(e[0])) for e in chunk]).cuda()
            att = torch.tensor([[1] * len(e[0]) + [0] * (L - len(e[0])) for e in chunk]).cuda()
            lab = torch.tensor([e[1] + [-100] * (L - len(e[1])) for e in chunk]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100)
            (loss / (len(exs) / batch_size)).backward()
        grads[t] = torch.cat([p.grad.flatten().float() for p in params]).cpu().numpy()
    n = len(traits)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            M[i, j] = float(grads[traits[i]] @ grads[traits[j]] / (np.linalg.norm(grads[traits[i]]) * np.linalg.norm(grads[traits[j]])))
    return dict(traits=traits, cosine=M.tolist())
