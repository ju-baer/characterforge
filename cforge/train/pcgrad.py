"""PCGrad (Yu et al. 2020) on flat gradient vectors. Works with numpy arrays or torch tensors."""
from __future__ import annotations

import random


def _clone(g):
    return g.clone() if hasattr(g, "clone") else g.copy()


def pcgrad(grads: list, rng: random.Random) -> list:
    """Project each task gradient onto the normal plane of every conflicting other gradient."""
    n = len(grads)
    proj = [_clone(g) for g in grads]
    for i in range(n):
        order = [j for j in range(n) if j != i]
        rng.shuffle(order)
        for j in order:
            dot = (proj[i] * grads[j]).sum()
            if dot < 0:
                denom = (grads[j] * grads[j]).sum() + 1e-12
                proj[i] = proj[i] - (dot / denom) * grads[j]
    return proj


def pcgrad_combine(grads: list, weights: list[float], rng: random.Random):
    proj = pcgrad(grads, rng)
    out = proj[0] * weights[0]
    for p, w in zip(proj[1:], weights[1:]):
        out = out + p * w
    return out
