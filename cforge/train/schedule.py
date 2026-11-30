"""Deterministic, budget-matched training schedules (pure python, unit-tested).

Guarantees
----------
* Every condition consumes `total_steps * batch_size` examples.
* Each trait owns a seeded example *stream*; the k-th example drawn for trait T is the same in
  every condition with the same seed. So A>B and B>A use exactly the same examples, and a
  single-trait run at 50% of training has seen exactly the stream prefix that the first half of
  a sequential run sees.
* Single-trait stages are NOT shuffled beyond the stream order (stream is itself epoch-shuffled),
  which keeps the prefix property. Mixed stages interleave their examples with a seeded shuffle.
"""
from __future__ import annotations

import random

from cforge.naming import ckpt_label


def largest_remainder(total: int, weights: dict[str, float]) -> dict[str, int]:
    s = sum(weights.values())
    raw = {k: total * v / s for k, v in weights.items()}
    base = {k: int(v) for k, v in raw.items()}
    rem = total - sum(base.values())
    for k in sorted(raw, key=lambda k: raw[k] - base[k], reverse=True)[:rem]:
        base[k] += 1
    return base


class Stream:
    def __init__(self, n: int, key: str):
        self.n, self.rng, self.perm, self.pos = n, random.Random(key), [], 0

    def take(self, k: int) -> list[int]:
        out = []
        while len(out) < k:
            if self.pos >= len(self.perm):
                self.perm = list(range(self.n))
                self.rng.shuffle(self.perm)
                self.pos = 0
            out.append(self.perm[self.pos])
            self.pos += 1
        return out


def build_plan(stages: list[dict], seed: int, batch_size: int, n_by_trait: dict[str, int],
               replay: float = 0.0) -> dict:
    """Return {'steps': [[(trait, idx) x batch_size] ...], 'stage_ends': [step counts], 'total_steps'}."""
    streams: dict[str, Stream] = {}

    def stream(t: str) -> Stream:
        if t not in streams:
            streams[t] = Stream(n_by_trait[t], f"stream:{seed}:{t}")
        return streams[t]

    steps: list[list[tuple[str, int]]] = []
    stage_ends: list[int] = []
    history: list[tuple[str, int]] = []
    for si, st in enumerate(stages):
        e = st["steps"] * batch_size
        r = int(round(replay * e)) if (si > 0 and history and replay > 0) else 0
        new_counts = largest_remainder(e - r, st["weights"])
        new_items: list[tuple[str, int]] = []
        for t, c in new_counts.items():
            new_items += [(t, i) for i in stream(t).take(c)]
        items = list(new_items)
        if r:
            rr = random.Random(f"replay:{seed}:{si}")
            items += [history[rr.randrange(len(history))] for _ in range(r)]
        if len(st["weights"]) > 1 or r:
            random.Random(f"shuffle:{seed}:{si}").shuffle(items)
        history += new_items
        for k in range(st["steps"]):
            steps.append(items[k * batch_size:(k + 1) * batch_size])
        stage_ends.append(len(steps))
    return dict(steps=steps, stage_ends=stage_ends, total_steps=len(steps))


def save_map(total_steps: int, fracs: list[float], stage_ends: list[int]) -> dict[int, str]:
    """step -> checkpoint label. Stage ends are always saved, as is the final step."""
    out = {}
    for f in fracs:
        step = max(1, round(f * total_steps))
        out[step] = ckpt_label(step, total_steps)
    for s in stage_ends:
        out[s] = ckpt_label(s, total_steps)
    out[total_steps] = ckpt_label(total_steps, total_steps)
    return out
