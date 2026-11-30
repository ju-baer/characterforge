"""Budget estimator and spend ledger. Run `python -m cforge.analysis.cost` for the plan table.

All per-run timings are PLACEHOLDERS until you profile the pilot; pass measured values in.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

from cforge import config as C
from cforge import grid as G


def estimate(specs: list[dict], gpu: str = C.DEFAULT_GPU, train_sec_per_step: float = 1.6,
             train_overhead_sec: float = 90.0, eval_sec_per_ckpt: float = 150.0,
             merge_sec: float = 120.0, expand_dollars: float = 3.0) -> dict:
    rate = C.GPU_RATES_PER_HOUR[gpu] / 3600.0
    by_tier = defaultdict(lambda: dict(train=0.0, eval=0.0, n_runs=0, n_evals=0))
    for s in specs:
        n_ev = len(G.eval_specs_for(s))
        row = by_tier[s["tier"]]
        row["n_evals"] += n_ev
        row["eval"] += n_ev * eval_sec_per_ckpt * rate
        if s["kind"] == "train":
            steps = sum(st["steps"] for st in s["stages"])
            mult = 1.35 if s["method"] == "kl" else 1.1 if s["method"] == "pcgrad" else 1.0
            row["train"] += (steps * train_sec_per_step * mult + train_overhead_sec) * rate
            row["n_runs"] += 1
        elif s["kind"] == "merge":
            row["train"] += merge_sec * rate
            row["n_runs"] += 1
    total = sum(r["train"] + r["eval"] for r in by_tier.values()) + expand_dollars
    return dict(by_tier={k: dict(v) for k, v in sorted(by_tier.items())}, total=total, gpu=gpu)


def log_cost(ledger_dir: str, kind: str, name: str, seconds: float, gpu: str) -> None:
    os.makedirs(ledger_dir, exist_ok=True)
    rec = dict(kind=kind, name=name, seconds=seconds, gpu=gpu, dollars=seconds * C.GPU_RATES_PER_HOUR[gpu] / 3600)
    fn = os.path.join(ledger_dir, f"{kind}__{name}.json".replace("/", "_"))
    with open(fn, "w") as f:
        json.dump(rec, f)


def spent(ledger_dir: str) -> dict:
    tot, by_kind = 0.0, defaultdict(float)
    if os.path.isdir(ledger_dir):
        for fn in os.listdir(ledger_dir):
            r = json.load(open(os.path.join(ledger_dir, fn)))
            tot += r["dollars"]
            by_kind[r["kind"]] += r["dollars"]
    return dict(total=tot, by_kind=dict(by_kind))


if __name__ == "__main__":
    specs = G.full_grid()
    est = estimate(specs)
    print(f"GPU={est['gpu']}  (placeholder timings; profile the pilot and re-run)\n")
    print(f"{'tier':>4} {'runs':>5} {'evals':>6} {'train$':>8} {'eval$':>8}")
    for t, r in est["by_tier"].items():
        print(f"{t:>4} {r['n_runs']:>5} {r['n_evals']:>6} {r['train']:>8.2f} {r['eval']:>8.2f}")
    print(f"\nTOTAL est: ${est['total']:.2f}  (budget $100; keep >=15% reserve)")
