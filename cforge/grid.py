"""Experiment grid E0-E8 as plain run-spec dicts. Pure python; no Modal needed.

Spec fields: run_id, cond, exp, tier, family, model_key, model, kind ('base'|'train'|'merge'), seed,
method, replay, stages, save_fracs, data_version, and for merges: merge={method,coefs,sources,density}.

Tiers control spend order (run in tier order, look at results, only then continue):
  0 pilot (gate)            1 E1+E2+E3 core         2 E4 replay + E7 control + E5 held-out mixtures
  3 E6 baselines + merges   4 ICC runs (need fitted model)   5 E8 replication
"""
from __future__ import annotations

import itertools

from cforge import config as C
from cforge.naming import cond_name, merge_cond_name, run_id

T = C.TOTAL_STEPS
SEEDS_MAIN = (0, 1, 2)
SEEDS_E6 = (10, 11, 12)  # fresh seeds: E6 runs never share data order with runs used to fit models
PAIRS = [("W", "A"), ("W", "C"), ("A", "C")]


def _stage(weights: dict[str, float], steps: int) -> dict:
    return {"weights": weights, "steps": steps}


def single_stage(traits: list[str], weights: list[float] | None = None) -> list[dict]:
    w = weights or [1 / len(traits)] * len(traits)
    return [_stage(dict(zip(traits, w)), T)]


def sequential(order: list[str]) -> list[dict]:
    n = len(order)
    return [_stage({t: 1.0}, T // n) for t in order]


def make_spec(model_key: str, exp: str, tier: int, stages: list[dict], seed: int, family: str,
              method: str = "sft", replay: float = 0.0, save_fracs=(1.0,), tags: dict | None = None) -> dict:
    cond = cond_name(stages, method, replay)
    spec = dict(
        run_id=run_id(model_key, cond, seed), cond=cond, exp=exp, tier=tier, family=family,
        model_key=model_key, model=C.MODELS[model_key], kind="train", seed=seed, method=method,
        replay=replay, stages=stages, save_fracs=list(save_fracs), data_version=C.DATA_VERSION,
    )
    if tags:
        spec.update(tags)
    return spec


def base_spec(model_key: str) -> dict:
    return dict(run_id=f"{model_key}__base", cond="base", exp="E0", tier=0, family="base", model_key=model_key,
                model=C.MODELS[model_key], kind="base", seed=0, method="none", replay=0.0)


def merge_spec(model_key: str, exp: str, tier: int, method: str, coefs: dict[str, float], seed: int,
               density: float = 0.5, tags: dict | None = None) -> dict:
    cond = merge_cond_name(method, coefs)
    srcs = {t: run_id(model_key, t, seed) for t in coefs if coefs[t]}
    spec = dict(
        run_id=run_id(model_key, cond, seed), cond=cond, exp=exp, tier=tier, family="merge", model_key=model_key,
        model=C.MODELS[model_key], kind="merge", seed=seed, method=method, replay=0.0,
        merge=dict(method=method, coefs=coefs, sources=srcs, density=density),
    )
    if tags:
        spec.update(tags)
    return spec


# ------------------------------------------------------------------ experiment blocks
def pilot(model_key=C.MAIN_MODEL, seeds=(0, 1)) -> list[dict]:
    out = [base_spec(model_key)]
    for s in seeds:
        for t in C.TRAITS:
            out.append(make_spec(model_key, "pilot", 0, single_stage([t]), s, "single", save_fracs=(0.5, 1.0)))
        out.append(make_spec(model_key, "pilot", 0, single_stage(["W", "A"]), s, "joint"))
        for order in (["W", "A"], ["A", "W"]):
            out.append(make_spec(model_key, "pilot", 0, sequential(order), s, "sequential", save_fracs=(0.5, 1.0)))
    return out


def e1_singles(model_key=C.MAIN_MODEL, seeds=SEEDS_MAIN) -> list[dict]:
    return [make_spec(model_key, "E1", 1, single_stage([t]), s, "single", save_fracs=C.SINGLE_SAVE_FRACS)
            for s in seeds for t in C.TRAITS]


def e2_joint(model_key=C.MAIN_MODEL, seeds=SEEDS_MAIN) -> list[dict]:
    out = []
    for s in seeds:
        for a, b in PAIRS:
            out.append(make_spec(model_key, "E2", 1, single_stage([a, b]), s, "joint"))
        out.append(make_spec(model_key, "E2", 1, single_stage(list(C.TRAITS)), s, "joint"))
    return out


def e3_order(model_key=C.MAIN_MODEL, seeds=SEEDS_MAIN) -> list[dict]:
    out = []
    for s in seeds:
        for a, b in PAIRS:
            for order in ([a, b], [b, a]):
                out.append(make_spec(model_key, "E3", 1, sequential(order), s, "sequential", save_fracs=(0.5, 1.0)))
    return out


def e3_triple_orders(model_key=C.MAIN_MODEL, seeds=(0,)) -> list[dict]:
    """GATED: only if pairwise order effects are visible."""
    return [make_spec(model_key, "E3b", 2, sequential(list(p)), s, "sequential")
            for s in seeds for p in itertools.permutations(C.TRAITS)]


def e4_replay(model_key=C.MAIN_MODEL, seeds=SEEDS_MAIN, replay=0.2) -> list[dict]:
    out = []
    for s in seeds:
        for a, b in PAIRS:
            for order in ([a, b], [b, a]):
                out.append(make_spec(model_key, "E4", 2, sequential(order), s, "sequential", replay=replay))
    return out


def e5_heldout_mixtures(model_key=C.MAIN_MODEL, seeds=(0, 1)) -> list[dict]:
    out = []
    for s in seeds:
        for a, b in PAIRS:
            for wa in (0.75, 0.25):
                out.append(make_spec(model_key, "E5", 2, single_stage([a, b], [wa, 1 - wa]), s, "joint"))
    return out


def e7_control(model_key=C.MAIN_MODEL, seeds=SEEDS_MAIN) -> list[dict]:
    return [make_spec(model_key, "E7", 2, single_stage([C.CONTROL_TRAIT]), s, "control", save_fracs=(0.5, 1.0))
            for s in seeds]


# ------------------------------------------------------------------ E6 targets and baselines
E6_SUBSETS = {"T1_WA": ["W", "A"], "T2_AC": ["A", "C"], "T3_WC": ["W", "C"], "T4_WAC": ["W", "A", "C"]}


def e6_baselines(model_key=C.MAIN_MODEL, seeds=SEEDS_E6) -> list[dict]:
    out = []
    for s in seeds:
        for t in C.TRAITS:  # singles at E6 seeds, needed as merge sources
            out.append(make_spec(model_key, "E6", 3, single_stage([t]), s, "single"))
    for name, traits in E6_SUBSETS.items():
        for s in seeds:
            tag = dict(target=name)
            out.append(make_spec(model_key, "E6", 3, single_stage(traits), s, "joint", tags=tag))
            out.append(make_spec(model_key, "E6", 3, sequential(traits), s, "sequential", tags=tag))
            out.append(make_spec(model_key, "E6", 3, single_stage(traits), s, "joint", method="kl", tags=tag))
            out.append(make_spec(model_key, "E6", 3, single_stage(traits), s, "joint", method="pcgrad", tags=tag))
            k = len(traits)
            eq = {t: 1.0 / k for t in traits}
            for m in ("linear", "ties", "dare"):
                out.append(merge_spec(model_key, "E6", 3, m, eq, s, tags=tag))
    return out


def merge_calibration(model_key=C.MAIN_MODEL, seed=0, levels=(0.0, 0.5, 1.0)) -> list[dict]:
    """Calibration design for ICC-merge: one-at-a-time and pairwise/triple factorial points, seed 0 only."""
    pts = set()
    for t in C.TRAITS:
        for v in levels:
            if v:
                pts.add(tuple(v if u == t else 0.0 for u in C.TRAITS))
    for a, b in PAIRS:
        for va in levels[1:]:
            for vb in levels[1:]:
                pts.add(tuple(va if u == a else vb if u == b else 0.0 for u in C.TRAITS))
    for v in levels[1:]:
        pts.add((v, v, v))
    return [merge_spec(model_key, "E6cal", 3, "linear", dict(zip(C.TRAITS, p)), seed) for p in sorted(pts)]


def icc_runs(model_key: str, mix_choices: dict[str, dict[str, float]], merge_choices: dict[str, dict[str, float]],
             seeds=SEEDS_E6, tag_prefix: str = "icc") -> list[dict]:
    """Dynamic specs produced AFTER fitting: ICC-chosen mixture weights (training) and merge coefficients."""
    out = []
    for target, w in mix_choices.items():
        w = {t: v for t, v in w.items() if v > 1e-9}
        for s in seeds:
            out.append(make_spec(model_key, "E6icc", 4, [_stage(w, T)], s, "joint", tags=dict(target=target, icc="mix")))
    for target, c in merge_choices.items():
        c = {t: v for t, v in c.items() if v > 1e-9}
        for s in seeds:
            out.append(merge_spec(model_key, "E6icc", 4, "linear", c, s, tags=dict(target=target, icc="merge")))
    return out


def e8_replication(model_key="smol1.7b", seeds=(0, 1)) -> list[dict]:
    out = [base_spec(model_key)]
    out += e1_singles(model_key, seeds)
    out += e2_joint(model_key, seeds)
    out += e3_order(model_key, seeds)
    for s in out:
        s["exp"] = "E8"
        s["tier"] = 5
    return out


def full_grid(model_key=C.MAIN_MODEL) -> list[dict]:
    specs = (pilot(model_key) + e1_singles(model_key) + e2_joint(model_key) + e3_order(model_key)
             + e4_replay(model_key) + e5_heldout_mixtures(model_key) + e7_control(model_key)
             + e6_baselines(model_key) + merge_calibration(model_key) + e8_replication())
    by_id: dict[str, dict] = {}
    for s in specs:  # pilot runs share run_ids with E1/E2/E3 runs: dedupe, union the checkpoint fractions
        if s["run_id"] in by_id:
            old = by_id[s["run_id"]]
            if "save_fracs" in old:
                old["save_fracs"] = sorted(set(old["save_fracs"]) | set(s.get("save_fracs", [])))
            continue
        by_id[s["run_id"]] = s
    return list(by_id.values())


# ------------------------------------------------------------------ eval specs
def eval_specs_for(spec: dict, vol_root: str = C.VOL) -> list[dict]:
    """One eval spec per checkpoint that should be evaluated."""
    from cforge.train.schedule import save_map, build_plan  # noqa: F401  (import check)

    rid = spec["run_id"]
    if spec["kind"] == "base":
        return [dict(run_id=rid, ckpt="f0.000", kind="base", path=None, model=spec["model"])]
    if spec["kind"] == "merge":
        return [dict(run_id=rid, ckpt="f1.000", kind="merged", path=f"{vol_root}/merged/{rid}", model=spec["model"])]
    total = sum(st["steps"] for st in spec["stages"])
    stage_ends, acc = [], 0
    for st in spec["stages"]:
        acc += st["steps"]
        stage_ends.append(acc)
    labels = sorted(set(save_map(total, spec["save_fracs"], stage_ends).values()))
    return [dict(run_id=rid, ckpt=l, kind="adapter", path=f"{vol_root}/adapters/{rid}/{l}", model=spec["model"]) for l in labels]
