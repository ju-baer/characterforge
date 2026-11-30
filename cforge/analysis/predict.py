"""Additive-plus-pairwise interaction model (H4) used both for prediction and by ICC.

   d_k(w) = sum_t (a_tk w_t + b_tk w_t^2)  +  sum_{s<t} gamma_stk * w_s * w_t

w is the dose vector: training-mixture fractions (data mixing) or merge coefficients (adapter merging).
Fit uses only single-trait observations (a, b) and multi-trait observations (gamma). Everything
generic goes through `Observation`s so the same code fits training-mixture and merge models.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cforge.analysis.tables import Results, ckpt_frac, parse_weights


@dataclass
class Observation:
    weights: dict[str, float]
    deltas: dict[str, float]  # outcome -> delta from base
    seed: int = 0
    tag: str = ""


class InteractionModel:
    def __init__(self, traits=("W", "A", "C"), ridge: float = 1e-8):
        self.traits = tuple(traits)
        self.ridge = ridge
        self.a: dict[tuple[str, str], float] = {}
        self.b: dict[tuple[str, str], float] = {}
        self.g: dict[tuple[str, str, str], float] = {}
        self.outcomes: list[str] = []

    # ------------------------------------------------------------- fitting
    def fit(self, obs: list[Observation], outcomes: list[str], use_quadratic: bool = True,
            use_pairwise: bool = True) -> "InteractionModel":
        self.outcomes = list(outcomes)
        singles = [o for o in obs if sum(1 for v in o.weights.values() if v > 0) == 1]
        multi = [o for o in obs if sum(1 for v in o.weights.values() if v > 0) >= 2]
        for k in outcomes:
            for t in self.traits:
                pts = [(o.weights[t], o.deltas.get(k, np.nan)) for o in singles if o.weights.get(t, 0) > 0]
                pts = [(f, d) for f, d in pts if not np.isnan(d)]
                if not pts:
                    self.a[(t, k)] = self.b[(t, k)] = 0.0
                    continue
                f = np.array([p[0] for p in pts])
                d = np.array([p[1] for p in pts])
                X = np.stack([f, f ** 2], 1) if use_quadratic and len(set(f)) >= 2 else f[:, None]
                coef = np.linalg.solve(X.T @ X + self.ridge * np.eye(X.shape[1]), X.T @ d)
                self.a[(t, k)] = float(coef[0])
                self.b[(t, k)] = float(coef[1]) if X.shape[1] > 1 else 0.0
            pairs = list(itertools.combinations(self.traits, 2))
            for s, t in pairs:
                self.g[(s, t, k)] = 0.0
            if not use_pairwise or not multi:
                continue
            rows, ys = [], []
            for o in multi:
                d = o.deltas.get(k, np.nan)
                if np.isnan(d):
                    continue
                add = sum(self._single(t, k, o.weights.get(t, 0.0)) for t in self.traits)
                rows.append([o.weights.get(s, 0.0) * o.weights.get(t, 0.0) for s, t in pairs])
                ys.append(d - add)
            if rows:
                X, y = np.asarray(rows), np.asarray(ys)
                g = np.linalg.solve(X.T @ X + self.ridge * np.eye(len(pairs)), X.T @ y)
                for (s, t), v in zip(pairs, g):
                    self.g[(s, t, k)] = float(v)
        return self

    # ------------------------------------------------------------- prediction
    def _single(self, t: str, k: str, w: float) -> float:
        return self.a.get((t, k), 0.0) * w + self.b.get((t, k), 0.0) * w * w

    def predict(self, weights: dict[str, float], pairwise: bool = True) -> dict[str, float]:
        out = {}
        for k in self.outcomes:
            v = sum(self._single(t, k, weights.get(t, 0.0)) for t in self.traits)
            if pairwise:
                for s, t in itertools.combinations(self.traits, 2):
                    v += self.g.get((s, t, k), 0.0) * weights.get(s, 0.0) * weights.get(t, 0.0)
            out[k] = v
        return out


# ------------------------------------------------------------------ building observations
def observations_from_runs(res: Results, model: str, seeds: list[int], joint_conds: list[str],
                           outcomes: list[str]) -> list[Observation]:
    """Singles (every saved checkpoint = a dose) + the listed single-stage joint conditions."""
    obs = []
    for s in seeds:
        for t in ("W", "A", "C"):
            for ck in res.ckpts(model, t, s):
                d = {k: res.delta(model, t, s, ck, k) for k in outcomes}
                obs.append(Observation({t: ckpt_frac(ck)}, d, s, f"{t}@{ck}"))
        for c in joint_conds:
            if res.has(model, c, s):
                d = {k: res.delta(model, c, s, "f1.000", k) for k in outcomes}
                obs.append(Observation(parse_weights(c), d, s, c))
    return obs


def observations_from_merges(res: Results, model: str, coefs_list: list[dict[str, float]], seed: int,
                             outcomes: list[str], method: str = "linear") -> list[Observation]:
    from cforge.naming import merge_cond_name

    obs = []
    for coefs in coefs_list:
        cond = merge_cond_name(method, coefs)
        if res.has(model, cond, seed):
            d = {k: res.delta(model, cond, seed, "f1.000", k) for k in outcomes}
            obs.append(Observation({t: v for t, v in coefs.items() if v}, d, seed, cond))
    return obs


# ------------------------------------------------------------------ evaluation of predictions
def evaluate_predictions(model_fit: InteractionModel, test_obs: list[Observation], scales: dict[str, float]) -> pd.DataFrame:
    rows = []
    for o in test_obs:
        full = model_fit.predict(o.weights, pairwise=True)
        add = model_fit.predict(o.weights, pairwise=False)
        for k in model_fit.outcomes:
            if np.isnan(o.deltas.get(k, np.nan)):
                continue
            rows.append(dict(tag=o.tag, seed=o.seed, outcome=k, observed=o.deltas[k], pred_full=full[k],
                             pred_additive=add[k], scale=scales.get(k, 1.0)))
    return pd.DataFrame(rows)


def skill_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per test tag: standardized RMSE for full vs additive model, skill = 1 - MSE_full/MSE_additive,
    and correlation of predicted vs observed over outcomes (a profile-level check)."""
    rows = []
    for tag, g in df.groupby("tag"):
        e_full = ((g.observed - g.pred_full) / g.scale) ** 2
        e_add = ((g.observed - g.pred_additive) / g.scale) ** 2
        corr = np.corrcoef(g.observed / g.scale, g.pred_full / g.scale)[0, 1] if len(g) > 2 else np.nan
        rows.append(dict(tag=tag, n=len(g), rmse_full=float(np.sqrt(e_full.mean())),
                         rmse_additive=float(np.sqrt(e_add.mean())),
                         skill_vs_additive=float(1 - e_full.sum() / max(e_add.sum(), 1e-12)), corr_full=float(corr)))
    return pd.DataFrame(rows)


def proxy_vs_interaction(cosines: dict[str, float], gammas: dict[tuple[str, str], list[float]]) -> dict:
    """Spearman correlation between a pairwise proxy (cosine) and |gamma| pooled over (pair, outcome).
    Only 3 pairs exist, so treat as descriptive, not inferential."""
    from scipy.stats import spearmanr

    xs, ys = [], []
    for pair, gs in gammas.items():
        key = "".join(pair)
        for g in gs:
            xs.append(cosines[key]); ys.append(abs(g))
    if len(set(xs)) < 2:
        return dict(rho=np.nan, n=len(xs))
    r = spearmanr(xs, ys)
    return dict(rho=float(r[0]), p=float(r[1]), n=len(xs))
