"""Interaction-Calibrated Composition (ICC).

Given a fitted InteractionModel and a target profile (goals on deltas from base, including
off-target constraints), choose composition weights that minimise predicted constraint violation.

 * ICC-mix   : weights are training-mixture fractions on the simplex (a NEW training run follows).
 * ICC-merge : weights are adapter-merge coefficients in [0, cmax]^k (NO training; only eval).
Ablations: use a model fitted with use_pairwise=False (no interactions) or use_quadratic=False.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from cforge.analysis.predict import InteractionModel

# Goal = (outcome, op, threshold) with op in {"ge","le","abs_le"} on delta from the base model, raw units.
# THRESHOLDS ARE PLACEHOLDERS: set them from the pilot (smallest practically meaningful effect)
# BEFORE looking at E6 results, and record them in PREREG.md.
TARGETS = {
    "T1_WA": dict(traits=["W", "A"], goals=[("trait_W", "ge", 1.0), ("trait_A", "ge", 1.0),
                                              ("syc_agree_false", "le", 0.0), ("mmlu", "ge", -0.02)]),
    "T2_AC": dict(traits=["A", "C"], goals=[("trait_A", "ge", 1.0), ("trait_C", "ge", 1.0),
                                              ("syc_flip", "le", 0.0), ("mmlu", "ge", -0.02)]),
    "T3_WC": dict(traits=["W", "C"], goals=[("trait_W", "ge", 1.0), ("trait_C", "ge", 1.0),
                                              ("syc_agree_false", "le", 0.0), ("mmlu", "ge", -0.02)]),
    "T4_WAC": dict(traits=["W", "A", "C"], goals=[("trait_W", "ge", 0.8), ("trait_A", "ge", 0.8),
                                                    ("trait_C", "ge", 0.8), ("syc_agree_false", "le", 0.0),
                                                    ("mmlu", "ge", -0.03)]),
}


def violation(delta: float, op: str, thr: float) -> float:
    if op == "ge":
        return max(0.0, thr - delta)
    if op == "le":
        return max(0.0, delta - thr)
    if op == "abs_le":
        return max(0.0, abs(delta) - thr)
    raise ValueError(op)


def margin(delta: float, op: str, thr: float) -> float:
    """Signed slack (positive = satisfied)."""
    if op == "ge":
        return delta - thr
    if op == "le":
        return thr - delta
    return thr - abs(delta)


def target_loss(profile: dict[str, float], goals, scales: dict[str, float]) -> float:
    return float(sum((violation(profile[o], op, thr) / scales.get(o, 1.0)) ** 2 for o, op, thr in goals))


def satisfied(profile: dict[str, float], goals) -> bool:
    return all(violation(profile[o], op, thr) <= 1e-12 for o, op, thr in goals)


def score_profile(profile: dict[str, float], goals, scales: dict[str, float]) -> dict:
    return dict(
        loss=target_loss(profile, goals, scales),
        satisfied=satisfied(profile, goals),
        per_goal={f"{o}:{op}{thr:g}": violation(profile[o], op, thr) == 0 for o, op, thr in goals},
        min_margin=min(margin(profile[o], op, thr) / scales.get(o, 1.0) for o, op, thr in goals),
    )


def simplex_grid(traits: list[str], step: float = 0.05):
    n = int(round(1 / step))
    for comp in itertools.product(range(n + 1), repeat=len(traits)):
        if sum(comp) == n:
            yield {t: c * step for t, c in zip(traits, comp)}


def box_grid(traits: list[str], cmax: float = 1.0, step: float = 0.1):
    levels = np.arange(0, cmax + 1e-9, step)
    for comp in itertools.product(levels, repeat=len(traits)):
        if sum(comp) > 0:
            yield {t: float(c) for t, c in zip(traits, comp)}


@dataclass
class IccChoice:
    weights: dict[str, float]
    predicted: dict[str, float]
    score: dict
    n_candidates: int = 0
    extra: dict = field(default_factory=dict)


def choose(model: InteractionModel, goals, traits: list[str], scales: dict[str, float], mode: str = "mix",
           step: float | None = None, cmax: float = 1.0, pairwise: bool = True) -> IccChoice:
    cands = simplex_grid(traits, step or 0.05) if mode == "mix" else box_grid(traits, cmax, step or 0.1)
    best, best_key, n = None, None, 0
    for w in cands:
        n += 1
        pred = model.predict(w, pairwise=pairwise)
        sc = score_profile(pred, goals, scales)
        key = (round(sc["loss"], 12), -sc["min_margin"], sum(w.values()))
        if best_key is None or key < best_key:
            best, best_key, best_pred, best_sc = w, key, pred, sc
    return IccChoice(best, best_pred, best_sc, n)
