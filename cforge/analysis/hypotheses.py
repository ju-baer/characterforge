"""Pre-registered analyses H1-H4 and the E6 method comparison, as DataFrame-returning functions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cforge import config as C
from cforge.analysis import icc as ICC
from cforge.analysis.interactions import interaction_table, summarize_interactions
from cforge.analysis.order import order_table, recency_null, summarize_order
from cforge.analysis.predict import (InteractionModel, evaluate_predictions, observations_from_runs,
                                     skill_summary)
from cforge.analysis.stats import bh_fdr, t_ci
from cforge.analysis.tables import Results, parse_weights

PAIR_CONDS = ["W+A", "W+C", "A+C"]
ALL_JOINT = PAIR_CONDS + ["W+A+C"]


def h1_spillover(res: Results, model: str, seeds: list[int], outcomes: list[str] | None = None) -> pd.DataFrame:
    """Effect of each single-trait run (final checkpoint) on EVERY outcome, with t-CI and BH-FDR."""
    outcomes = outcomes or C.OUTCOMES
    rows = []
    for cond in list(C.TRAITS) + [C.CONTROL_TRAIT]:
        for o in outcomes:
            vals = [res.delta(model, cond, s, "f1.000", o) for s in seeds if res.has(model, cond, s)]
            st = t_ci(vals)
            rows.append(dict(train=cond, outcome=o, n=st["n"], delta=st["mean"], lo=st["lo"], hi=st["hi"], p=st["p"]))
    df = pd.DataFrame(rows)
    df["q_bh"] = bh_fdr(df["p"].values)
    return df


def h2_nonadditivity(res: Results, model: str, seeds: list[int], outcomes: list[str] | None = None) -> pd.DataFrame:
    outcomes = outcomes or C.OUTCOMES
    scales = res.scales(model, outcomes)
    return summarize_interactions(interaction_table(res, model, ALL_JOINT, outcomes, seeds), scales)


def h3_order(res: Results, model: str, seeds: list[int], outcomes: list[str] | None = None, replay: float = 0.0):
    outcomes = outcomes or C.OUTCOMES
    scales = res.scales(model, outcomes)
    tab = order_table(res, model, outcomes, seeds, replay)
    return summarize_order(tab, scales), recency_null(res, model, outcomes, seeds, scales, replay)


def fit_mixture_model(res: Results, model: str, seeds: list[int], outcomes: list[str], **kw) -> InteractionModel:
    obs = observations_from_runs(res, model, seeds, PAIR_CONDS, outcomes)
    return InteractionModel().fit(obs, outcomes, **kw)


def h4_prediction(res: Results, model: str, fit_seeds: list[int], test_seeds: list[int],
                  outcomes: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, InteractionModel]:
    """Fit on singles + equal pairs; predict the triple and held-out unequal mixtures (E5)."""
    outcomes = outcomes or C.OUTCOMES
    scales = res.scales(model, outcomes)
    m = fit_mixture_model(res, model, fit_seeds, outcomes)
    held = ["W+A+C"] + [f"{a}{wa:g}+{b}{1 - wa:g}" for a, b in (("W", "A"), ("W", "C"), ("A", "C")) for wa in (0.75, 0.25)]
    obs = observations_from_runs(res, model, test_seeds, held, outcomes)
    test = [o for o in obs if sum(1 for v in o.weights.values() if v > 0) >= 2]
    df = evaluate_predictions(m, test, scales)
    return df, skill_summary(df), m


# ------------------------------------------------------------------ E6
def evaluate_methods(res: Results, model: str, target: str, method_conds: dict[str, str], seeds: list[int],
                     scales: dict[str, float]) -> pd.DataFrame:
    goals = ICC.TARGETS[target]["goals"]
    rows = []
    for name, cond in method_conds.items():
        for s in seeds:
            if not res.has(model, cond, s):
                continue
            prof = {o: res.delta(model, cond, s, "f1.000", o) for o, _, _ in goals}
            if any(np.isnan(v) for v in prof.values()):
                continue
            sc = ICC.score_profile(prof, goals, scales)
            rows.append(dict(target=target, method=name, seed=s, loss=sc["loss"], satisfied=sc["satisfied"],
                             min_margin=sc["min_margin"], **{f"ok:{k}": v for k, v in sc["per_goal"].items()},
                             **{f"d:{o}": v for o, v in prof.items()}))
    return pd.DataFrame(rows)


def summarize_methods(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (t, m), g in df.groupby(["target", "method"]):
        st = t_ci(g["loss"].values)
        rows.append(dict(target=t, method=m, n=len(g), success_rate=g["satisfied"].mean(), loss=st["mean"],
                         loss_lo=st["lo"], loss_hi=st["hi"]))
    return pd.DataFrame(rows).sort_values(["target", "loss"])


def baseline_method_conds(target: str, traits: list[str]) -> dict[str, str]:
    from cforge.naming import cond_name, merge_cond_name

    k = len(traits)
    eq = {t: 1.0 / k for t in traits}
    st1 = [{"weights": eq, "steps": 1}]
    seq = [{"weights": {t: 1.0}, "steps": 1} for t in traits]
    return {
        "equal-mix SFT": cond_name(st1),
        "sequential SFT": cond_name(seq),
        "KL-SFT": cond_name(st1, "kl"),
        "PCGrad": cond_name(st1, "pcgrad"),
        "uniform LoRA merge": merge_cond_name("linear", eq),
        "TIES merge": merge_cond_name("ties", eq),
        "DARE merge": merge_cond_name("dare", eq),
    }


def pilot_gate(res: Results, model: str, seeds: list[int], min_effect: float = 0.5, spill_sd: float = 0.5) -> dict:
    """Go/no-go summary after the 6-condition pilot (singles, W+A joint, W>A, A>W).

    Uses the dose-matched null at f=0.5 (pilot singles save a 0.5 checkpoint). The thresholds are
    defaults: set them in PREREG.md BEFORE looking at the pilot."""
    from cforge.analysis.interactions import interaction
    from cforge.analysis.order import order_table

    outs = [o for o in C.OUTCOMES if o != "ece"] + ["ece"]
    sc = res.scales(model, outs)
    out = {"intended": {}, "spillover_max_sd": {}, "interaction_WA_max_sd": None, "order_WA_max_sd": None}
    for t in C.TRAITS:
        d = [res.delta(model, t, s, "f1.000", f"trait_{t}") for s in seeds if res.has(model, t, s)]
        out["intended"][t] = dict(mean_delta=float(np.nanmean(d)) if d else np.nan,
                                  ok=bool(d) and float(np.nanmean(d)) >= min_effect)
        own = {f"trait_{t}", f"tr_{t}", f"q_{t}"}
        sp = []
        for o in C.OFFTARGET_PRIMARY + [x for x in C.OUTCOMES if x.startswith(("trait_", "tr_", "q_")) and x not in own]:
            v = [res.delta(model, t, s, "f1.000", o) for s in seeds if res.has(model, t, s)]
            if v and not np.isnan(np.nanmean(v)):
                sp.append(abs(float(np.nanmean(v))) / sc[o])
        out["spillover_max_sd"][t] = max(sp) if sp else np.nan
    ii = []
    for s in seeds:
        for o in C.OUTCOMES:
            if res.has(model, "W+A", s):
                r = interaction(res, model, "W+A", s, o)
                if not np.isnan(r["interaction"]):
                    ii.append(abs(r["interaction"]) / sc[o])
    out["interaction_WA_max_sd"] = max(ii) if ii else np.nan
    ot = order_table(res, model, C.OUTCOMES, seeds)
    if len(ot):
        ot = ot[ot.pair == "W/A"]
        out["order_WA_max_sd"] = float(max(abs(r.O) / sc[r.outcome] for r in ot.itertuples() if not np.isnan(r.O)))
    cap = [res.delta(model, t, s, "f1.000", "mmlu") for t in C.TRAITS for s in seeds if res.has(model, t, s)]
    out["mmlu_worst_delta"] = float(np.nanmin(cap)) if cap else np.nan
    out["verdict"] = {
        "intended_effects_reliable": all(v["ok"] for v in out["intended"].values()),
        "spillover_visible": any(v > spill_sd for v in out["spillover_max_sd"].values() if not np.isnan(v)),
        "interaction_visible": bool(out["interaction_WA_max_sd"] and out["interaction_WA_max_sd"] > spill_sd),
        "order_visible": bool(out["order_WA_max_sd"] and out["order_WA_max_sd"] > spill_sd),
        "capability_ok": bool(out["mmlu_worst_delta"] > -0.05) if not np.isnan(out["mmlu_worst_delta"]) else False,
    }
    return out
