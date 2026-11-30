"""Order effects (H3) and the recency/forgetting null (E4).

O_AB = C(A>B) - C(B>A) at the final checkpoint, per seed and outcome.
Recency-only null: a one-parameter model in which the final profile is
        d(A>B) = x_B + rho * x_A,      x_T = single-trait effect at half dose,
with a shared retention factor rho in [0,1] fitted by least squares over all order runs.
If this explains the order effects, they are recency/forgetting; the unexplained remainder is
path dependence beyond forgetting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cforge.analysis.interactions import single_delta_at
from cforge.analysis.stats import bh_fdr, t_ci
from cforge.analysis.tables import Results

PAIRS = [("W", "A"), ("W", "C"), ("A", "C")]


def order_table(res: Results, model: str, outcomes: list[str], seeds: list[int], replay: float = 0.0) -> pd.DataFrame:
    suf = f"|r{replay:g}" if replay > 0 else ""
    rows = []
    for a, b in PAIRS:
        for s in seeds:
            ab, ba = f"{a}>{b}{suf}", f"{b}>{a}{suf}"
            if not (res.has(model, ab, s) and res.has(model, ba, s)):
                continue
            for o in outcomes:
                rows.append(dict(pair=f"{a}/{b}", seed=s, outcome=o,
                                 O=res.val(model, ab, s, "f1.000", o) - res.val(model, ba, s, "f1.000", o)))
    return pd.DataFrame(rows)


def summarize_order(df: pd.DataFrame, scales: dict[str, float] | None = None) -> pd.DataFrame:
    rows = []
    for (p, o), g in df.groupby(["pair", "outcome"]):
        s = t_ci(g["O"].values)
        rows.append(dict(pair=p, outcome=o, n_seeds=s["n"], O=s["mean"], lo=s["lo"], hi=s["hi"], p=s["p"],
                         O_std=s["mean"] / scales[o] if scales else np.nan))
    out = pd.DataFrame(rows)
    if len(out):
        out["q_bh"] = bh_fdr(out["p"].values)
    return out


def recency_null(res: Results, model: str, outcomes: list[str], seeds: list[int], scales: dict[str, float],
                 replay: float = 0.0) -> dict:
    suf = f"|r{replay:g}" if replay > 0 else ""
    y, xa, xb, meta = [], [], [], []
    for a, b in PAIRS:
        for s in seeds:
            for first, second in ((a, b), (b, a)):
                cond = f"{first}>{second}{suf}"
                if not res.has(model, cond, s):
                    continue
                for o in outcomes:
                    d = res.delta(model, cond, s, "f1.000", o) / scales[o]
                    x1 = single_delta_at(res, model, first, s, o, 0.5) / scales[o]
                    x2 = single_delta_at(res, model, second, s, o, 0.5) / scales[o]
                    if np.isnan([d, x1, x2]).any():
                        continue
                    y.append(d); xa.append(x1); xb.append(x2)
                    meta.append((f"{first}>{second}", s, o))
    y, xa, xb = map(np.asarray, (y, xa, xb))
    if len(y) == 0:
        return dict(rho=np.nan, r2_profile=np.nan, r2_order=np.nan, n=0)
    rho = float(np.clip(((y - xb) * xa).sum() / max((xa ** 2).sum(), 1e-12), 0.0, 1.0))
    pred = xb + rho * xa
    r2_profile = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)

    # order-effect level: pair up A>B with B>A
    key = {m: i for i, m in enumerate(meta)}
    o_obs, o_pred = [], []
    for (name, s, o), i in key.items():
        first, second = name.split(">")
        j = key.get((f"{second}>{first}", s, o))
        if j is None or first > second:
            continue
        o_obs.append(y[i] - y[j])
        o_pred.append(pred[i] - pred[j])
    o_obs, o_pred = np.asarray(o_obs), np.asarray(o_pred)
    ss_tot = (o_obs ** 2).sum()
    r2_order = float(1 - ((o_obs - o_pred) ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")
    return dict(rho=rho, r2_profile=float(r2_profile), r2_order=r2_order, n=len(y),
                resid_order_rms=float(np.sqrt(np.mean((o_obs - o_pred) ** 2))) if len(o_obs) else np.nan)
