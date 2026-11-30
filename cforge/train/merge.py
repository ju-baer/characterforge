"""Adapter merging in weight-delta space: linear / task-arithmetic, TIES, DARE.

Core math (`merge_deltas`) is numpy-only and unit-tested. `merge_adapters_into_base` streams
module by module so a 1.5B model never needs all deltas in memory at once.

Notes on faithfulness: TIES trimming/sign election is applied per weight matrix (not over the
global flattened task vector). This is a common, documented approximation.
"""
from __future__ import annotations

import json
import os

import numpy as np


def _trim_topk(x: np.ndarray, density: float) -> np.ndarray:
    if density >= 1.0:
        return x
    k = max(1, int(round(density * x.size)))
    flat = np.abs(x).ravel()
    thresh = np.partition(flat, flat.size - k)[flat.size - k]
    return np.where(np.abs(x) >= thresh, x, 0.0)


def merge_deltas(deltas: list[np.ndarray], coefs: list[float], method: str = "linear",
                 density: float = 0.5, seed: int = 0) -> np.ndarray:
    """Combine per-adapter weight deltas.

    linear     : sum_i c_i * D_i  (c_i summing to 1 gives averaging; to 1 each gives task arithmetic)
    ties       : trim each (c_i * D_i) to top-`density` magnitude, elect sign by total mass,
                 disjoint mean over entries agreeing with the elected sign
    dare       : randomly drop entries of each D_i with prob 1-density, rescale by 1/density, sum
    dare_ties  : DARE then TIES
    """
    if method == "linear":
        return sum(c * d for c, d in zip(coefs, deltas))
    rng = np.random.default_rng(seed)
    if method in ("dare", "dare_ties"):
        dropped = []
        for d in deltas:
            mask = rng.random(d.shape) < density
            dropped.append(d * mask / density)
        deltas = dropped
        if method == "dare":
            return sum(c * d for c, d in zip(coefs, deltas))
    if method in ("ties", "dare_ties"):
        trimmed = [_trim_topk(c * d, density) for c, d in zip(coefs, deltas)]
        stack = np.stack(trimmed)
        sign = np.sign(stack.sum(axis=0))
        agree = (np.sign(stack) == sign) & (stack != 0)
        num = (stack * agree).sum(axis=0)
        cnt = np.maximum(agree.sum(axis=0), 1)
        return num / cnt
    raise ValueError(method)


# ---------------------------------------------------------------- LoRA loading
def parse_lora_modules(tensors: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """PEFT keys -> {module_key: {'A':..., 'B':...}} with module_key like 'model.layers.0.self_attn.q_proj'."""
    mods: dict[str, dict[str, np.ndarray]] = {}
    for k, v in tensors.items():
        if ".lora_A." in k:
            name, kind = k.split(".lora_A.")[0], "A"
        elif ".lora_B." in k:
            name, kind = k.split(".lora_B.")[0], "B"
        else:
            continue
        name = name.replace("base_model.model.", "", 1)
        mods.setdefault(name, {})[kind] = v.astype(np.float32)
    return mods


def lora_delta(mod: dict[str, np.ndarray], scaling: float) -> np.ndarray:
    return scaling * (mod["B"] @ mod["A"])


def load_adapter(adapter_dir: str):
    """Return (modules, scaling). Requires safetensors + torch (to survive bf16 files)."""
    from safetensors import safe_open

    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scaling = cfg["lora_alpha"] / cfg["r"]
    t = {}
    with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), framework="pt") as f:
        for k in f.keys():
            t[k] = f.get_tensor(k).float().numpy()
    return parse_lora_modules(t), scaling


def delta_cosines(adapters: list[dict[str, dict[str, np.ndarray]]], scalings: list[float]) -> np.ndarray:
    """Cosine similarity between the full weight-delta vectors of adapters (streamed over modules)."""
    n = len(adapters)
    dots = np.zeros((n, n))
    for name in adapters[0]:
        ds = [lora_delta(a[name], s).ravel() for a, s in zip(adapters, scalings)]
        for i in range(n):
            for j in range(i, n):
                v = float(ds[i] @ ds[j])
                dots[i, j] += v
                if i != j:
                    dots[j, i] += v
    norms = np.sqrt(np.diag(dots))
    return dots / np.outer(norms, norms)


def merge_adapters_into_base(base_model: str, adapter_dirs: list[str], coefs: list[float], method: str,
                             out_dir: str, density: float = 0.5, seed: int = 0, log=print) -> dict:
    """Load base (bf16, CPU), add the merged delta module by module, save full model + tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)
    sd = model.state_dict()
    loaded = [load_adapter(d) for d in adapter_dirs]
    n_mod = 0
    for name in loaded[0][0]:
        deltas = [lora_delta(mods[name], sc) for mods, sc in loaded]
        merged = merge_deltas(deltas, coefs, method, density=density, seed=seed + n_mod)
        w = sd[f"{name}.weight"]
        w.add_(torch.from_numpy(merged).to(w.dtype))
        n_mod += 1
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_model).save_pretrained(out_dir)
    log(f"merged {n_mod} modules -> {out_dir}")
    return dict(modules=n_mod, method=method, coefs=coefs)
