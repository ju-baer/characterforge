"""Canonical condition / run naming. Conditions are human-readable and stable keys."""
from __future__ import annotations


def cond_name(stages: list[dict], method: str = "sft", replay: float = 0.0) -> str:
    """'W', 'W+A', 'W0.75+A0.25', 'W>A', 'W>A>C', with '|kl', '|pcgrad', '|r0.2' suffixes."""
    parts = []
    for st in stages:
        w = st["weights"]
        if len(w) == 1:
            parts.append(next(iter(w)))
            continue
        vals = list(w.values())
        if all(abs(v - vals[0]) < 1e-9 for v in vals):
            parts.append("+".join(w))
        else:
            parts.append("+".join(f"{t}{v:g}" for t, v in w.items()))
    s = ">".join(parts)
    if method != "sft":
        s += f"|{method}"
    if replay > 0:
        s += f"|r{replay:g}"
    return s


def merge_cond_name(method: str, coefs: dict[str, float]) -> str:
    inner = "+".join(f"{t}{v:.2f}" for t, v in coefs.items() if v)
    return f"merge:{method}:{inner}"


def run_id(model_key: str, cond: str, seed: int) -> str:
    safe = (
        cond.replace(">", "to").replace("+", "p").replace("|", "-").replace(":", "-").replace(" ", "")
    )
    return f"{model_key}__{safe}__s{seed}"


def ckpt_label(step: int, total_steps: int) -> str:
    return f"f{step / total_steps:.3f}"
