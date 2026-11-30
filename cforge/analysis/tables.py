"""Results container: lookup of metric values by (model, condition, seed, checkpoint, outcome)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from cforge.naming import run_id


def ckpt_frac(label: str) -> float:
    return float(label[1:])


class Results:
    def __init__(self, metrics: pd.DataFrame, registry: pd.DataFrame, items: pd.DataFrame | None = None):
        self.metrics, self.registry, self.items = metrics, registry, items
        self._v = {(r.run_id, r.ckpt, r.outcome): r.value for r in metrics.itertuples()}
        self._ckpts: dict[str, list[str]] = {}
        for rid, ck in metrics[["run_id", "ckpt"]].drop_duplicates().itertuples(index=False):
            self._ckpts.setdefault(rid, []).append(ck)
        self._items_idx = None

    @classmethod
    def load(cls, d: str, with_items: bool = True) -> "Results":
        m = pd.read_csv(os.path.join(d, "metrics.csv"))
        r = pd.read_csv(os.path.join(d, "registry.csv"))
        it = None
        p = os.path.join(d, "items.csv.gz")
        if with_items and os.path.exists(p):
            it = pd.read_csv(p)
        return cls(m, r, it)

    # ---- lookups
    def rid(self, model: str, cond: str, seed: int) -> str:
        return run_id(model, cond, seed)

    def has(self, model: str, cond: str, seed: int, ckpt: str = "f1.000") -> bool:
        return ckpt in self._ckpts.get(self.rid(model, cond, seed), [])

    def ckpts(self, model: str, cond: str, seed: int) -> list[str]:
        return sorted(self._ckpts.get(self.rid(model, cond, seed), []), key=ckpt_frac)

    def val(self, model: str, cond: str, seed: int, ckpt: str, outcome: str) -> float:
        return self._v.get((self.rid(model, cond, seed), ckpt, outcome), np.nan)

    def base(self, model: str, outcome: str) -> float:
        return self._v.get((f"{model}__base", "f0.000", outcome), np.nan)

    def delta(self, model: str, cond: str, seed: int, ckpt: str, outcome: str) -> float:
        return self.val(model, cond, seed, ckpt, outcome) - self.base(model, outcome)

    def seeds(self, model: str, cond: str) -> list[int]:
        prefix = f"{model}__{self.rid(model, cond, 0).split('__')[1]}__s"
        out = []
        for rid in self._ckpts:
            if rid.startswith(prefix):
                tail = rid[len(prefix):]
                if tail.isdigit():
                    out.append(int(tail))
        return sorted(out)

    def scales(self, model: str, outcomes: list[str]) -> dict[str, float]:
        """Outcome scale = SD of final-checkpoint values over all trained runs of this model (floor 1e-6)."""
        sc = {}
        for k in outcomes:
            vals = [v for (rid, ck, o), v in self._v.items()
                    if o == k and rid.startswith(model + "__") and not rid.endswith("__base") and ck == "f1.000"]
            sc[k] = float(np.nanstd(vals)) if len(vals) > 1 else 1.0
            sc[k] = max(sc[k], 1e-6)
        return sc

    # ---- item-level access for bootstraps
    def _idx(self):
        if self._items_idx is None:
            self._items_idx = {k: g.set_index("item_id")["value"]
                               for k, g in self.items.groupby(["run_id", "ckpt", "outcome"])}
        return self._items_idx

    def item_vec(self, model: str, cond: str, seed: int, ckpt: str, outcome: str) -> pd.Series | None:
        if self.items is None:
            return None
        return self._idx().get((self.rid(model, cond, seed), ckpt, outcome))

    def base_item_vec(self, model: str, outcome: str) -> pd.Series | None:
        if self.items is None:
            return None
        return self._idx().get((f"{model}__base", "f0.000", outcome))


def parse_weights(cond: str, traits=("W", "A", "C", "S")) -> dict[str, float]:
    """'W+A' -> equal weights; 'W0.75+A0.25' -> explicit. Single-stage joint conditions only."""
    toks = cond.split("|")[0].split("+")
    parsed = {}
    explicit = False
    for t in toks:
        name, num = t[0], t[1:]
        if num:
            explicit = True
            parsed[name] = float(num)
        else:
            parsed[name] = None
    if not explicit:
        return {k: 1.0 / len(parsed) for k in parsed}
    return parsed


def fmt_weights(weights: dict[str, float]) -> str:
    vals = list(weights.values())
    if len(weights) == 1:
        return next(iter(weights))
    if all(abs(v - vals[0]) < 1e-9 for v in vals):
        return "+".join(weights)
    return "+".join(f"{t}{v:g}" for t, v in weights.items())
