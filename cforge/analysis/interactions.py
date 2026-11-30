"""Non-additivity (H2) with a DOSE-MATCHED additive null.

Matched-budget joint runs give each trait only a fraction w_t of the training budget, so the
right additive null is not  dC_A + dC_B  (each at full dose) but
        null(w) = sum_t dC_t(w_t),
where dC_t(f) is the single-trait dose-response read off the E1 checkpoints at fraction f.
Interaction:  I(mix) = dC_mix - null(w)   (computed per seed with the same seed's singles).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cforge.analysis.stats import bh_fdr, percentile_ci, t_ci
from cforge.analysis.tables import Results, ckpt_frac, parse_weights


def dose_curve(res: Results, model: str, trait: str, seed: int, outcome: str) -> tuple[np.ndarray, np.ndarray]:
    fr, de = [0.0], [0.0]
    for ck in res.ckpts(model, trait, seed):
        d = res.delta(model, trait, seed, ck, outcome)
        if not np.isnan(d):
            fr.append(ckpt_frac(ck))
            de.append(d)
    o = np.argsort(fr)
    return np.asarray(fr)[o], np.asarray(de)[o]


def single_delta_at(res: Results, model: str, trait: str, seed: int, outcome: str, f: float) -> float:
    fr, de = dose_curve(res, model, trait, seed, outcome)
    if len(fr) < 2:
        return np.nan
    return float(np.interp(f, fr, de))


def additive_null(res: Results, model: str, weights: dict[str, float], seed: int, outcome: str) -> float:
    return float(sum(single_delta_at(res, model, t, seed, outcome, w) for t, w in weights.items()))


def interaction(res: Results, model: str, cond: str, seed: int, outcome: str, ckpt: str = "f1.000") -> dict:
    w = parse_weights(cond)
    obs = res.delta(model, cond, seed, ckpt, outcome)
    null = additive_null(res, model, w, seed, outcome)
    return dict(cond=cond, seed=seed, outcome=outcome, observed=obs, null=null, interaction=obs - null)


def interaction_table(res: Results, model: str, conds: list[str], outcomes: list[str], seeds: list[int]) -> pd.DataFrame:
    rows = [interaction(res, model, c, s, o) for c in conds for o in outcomes for s in seeds if res.has(model, c, s)]
    return pd.DataFrame(rows)


def summarize_interactions(df: pd.DataFrame, scales: dict[str, float] | None = None) -> pd.DataFrame:
    """Per (cond, outcome): mean over seeds, t-CI, p, BH-FDR across all tests, standardized effect."""
    rows = []
    for (c, o), g in df.groupby(["cond", "outcome"]):
        s = t_ci(g["interaction"].values)
        rows.append(dict(cond=c, outcome=o, n_seeds=s["n"], I=s["mean"], lo=s["lo"], hi=s["hi"], p=s["p"],
                         I_std=s["mean"] / scales[o] if scales else np.nan))
    out = pd.DataFrame(rows)
    if len(out):
        out["q_bh"] = bh_fdr(out["p"].values)
    return out


# ------------------------------------------------------------------ hierarchical bootstrap
def _vec_at(res: Results, model: str, trait: str, seed: int, outcome: str, f: float):
    best = None
    for ck in res.ckpts(model, trait, seed):
        if abs(ckpt_frac(ck) - f) < 0.002:
            best = res.item_vec(model, trait, seed, ck, outcome)
    return best


def interaction_bootstrap(res: Results, model: str, cond: str, outcome: str, seeds: list[int], B: int = 2000,
                          rng: np.random.Generator | None = None, ckpt: str = "f1.000") -> dict:
    """Resample seeds AND prompts (shared prompt ids) jointly. Requires item-level table and
    that every dose fraction in `cond` exists as a saved single-trait checkpoint (0.25, 1/3, 0.5, 0.75)."""
    rng = rng or np.random.default_rng(0)
    w = parse_weights(cond)
    per_seed = []
    for s in seeds:
        mix = res.item_vec(model, cond, s, ckpt, outcome)
        singles = [_vec_at(res, model, t, s, outcome, f) for t, f in w.items()]
        base = res.base_item_vec(model, outcome)
        if mix is None or base is None or any(v is None for v in singles):
            continue
        ids = mix.index
        for v in singles + [base]:
            ids = ids.intersection(v.index)
        arr = np.stack([mix.loc[ids].values] + [v.loc[ids].values for v in singles] + [base.loc[ids].values])
        per_seed.append(arr.astype(float))
    if not per_seed:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, n_seeds=0)
    k = len(w)
    n_items = min(a.shape[1] for a in per_seed)
    per_seed = [a[:, :n_items] for a in per_seed]

    def stat(idx_items, seed_idx):
        vals = []
        for si in seed_idx:
            a = per_seed[si][:, idx_items]
            m = np.nanmean(a, axis=1)
            vals.append(m[0] - m[1:1 + k].sum() + (k - 1) * m[-1])
        return np.mean(vals)

    point = stat(np.arange(n_items), range(len(per_seed)))
    draws = []
    for _ in range(B):
        ii = rng.integers(0, n_items, n_items)
        ss = rng.integers(0, len(per_seed), len(per_seed))
        draws.append(stat(ii, ss))
    lo, hi = percentile_ci(draws)
    return dict(mean=float(point), lo=lo, hi=hi, n_seeds=len(per_seed))
