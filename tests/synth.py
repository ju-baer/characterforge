"""Synthetic experiment results with PLANTED effects, to test analysis code end to end."""
import numpy as np
import pandas as pd

from cforge.analysis.tables import Results
from cforge.naming import run_id

MODEL = "m"
OUTS = ["o1", "o2"]
A_COEF = {"W": {"o1": 2.0, "o2": 0.0}, "A": {"o1": 0.0, "o2": 1.5}, "C": {"o1": 0.5, "o2": 0.5}}
GAMMA = {("W", "A", "o1"): 1.0, ("A", "C", "o2"): -0.8}
RHO = 0.6
BASE = {"o1": 1.0, "o2": 3.0}
FRACS = [0.25, 0.333, 0.5, 0.75, 1.0]
PAIRS = [("W", "A"), ("W", "C"), ("A", "C")]


def lab(f):
    return f"f{f:.3f}"


def single(t, o, f):
    return A_COEF[t][o] * f


def mix(weights, o):
    v = sum(single(t, o, w) for t, w in weights.items())
    ts = [t for t in "WAC" if t in weights]
    for i, s in enumerate(ts):
        for t in ts[i + 1:]:
            v += GAMMA.get((s, t, o), 0.0) * weights[s] * weights[t]
    return v


def make_results(seeds=(0, 1, 2), noise=0.0, n_items=30, seed_offset=0.0):
    rng = np.random.default_rng(0)
    rows, irows = [], []

    def add(rid, ck, o, val):
        rows.append(dict(run_id=rid, ckpt=ck, outcome=o, value=val))
        for i in range(n_items):
            irows.append(dict(run_id=rid, ckpt=ck, outcome=o, item_id=f"i{i}", value=val + (i - (n_items - 1) / 2) * 0.01))

    for o in OUTS:
        add(f"{MODEL}__base", "f0.000", o, BASE[o])
    for s in seeds:
        eps = lambda: rng.normal(0, noise) if noise else 0.0
        for t in "WAC":
            for f in FRACS:
                for o in OUTS:
                    add(run_id(MODEL, t, s), lab(f), o, BASE[o] + single(t, o, f) + eps())
        joint = {"W+A": {"W": .5, "A": .5}, "W+C": {"W": .5, "C": .5}, "A+C": {"A": .5, "C": .5},
                 "W+A+C": {"W": 1 / 3, "A": 1 / 3, "C": 1 / 3}}
        for a, b in PAIRS:
            for wa in (0.75, 0.25):
                joint[f"{a}{wa:g}+{b}{1 - wa:g}"] = {a: wa, b: 1 - wa}
        for cond, w in joint.items():
            for o in OUTS:
                add(run_id(MODEL, cond, s), "f1.000", o, BASE[o] + mix(w, o) + eps())
        for a, b in PAIRS:
            for first, second in ((a, b), (b, a)):
                for o in OUTS:
                    v = single(second, o, .5) + RHO * single(first, o, .5)
                    add(run_id(MODEL, f"{first}>{second}", s), "f1.000", o, BASE[o] + v + eps())
    return Results(pd.DataFrame(rows), pd.DataFrame(columns=["run_id"]), pd.DataFrame(irows))
