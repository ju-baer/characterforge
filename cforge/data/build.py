"""Template-based dataset builder (pilot scale) + shared dataset utilities.

Design principles
-----------------
* Every scenario carries a style-neutral `core` (the facts / advice). All three styles
  render the SAME core, so the intended trait is the only thing that differs.
* Trait arms use DISJOINT scenarios, balanced by category, so a joint W+A run never sees
  the same prompt with contradictory targets.
* A separate `paired_eval` set renders every scenario in all three styles. It is never
  trained on; it is used for construct validation of the judge (judge must rank the
  intended style highest on same-content pairs).
* A shuffled-style control arm `S` pools examples from all arms and is labelled as one
  trait, so any effect that survives is a data-format / pipeline artifact, not style.
* Template data is for pilots, tests and as few-shot seeds. Full-scale data comes from
  expand.py. Do NOT report template-only results as the main result.

CLI: python -m cforge.data.build --out data/v1 --n-per-trait 250 --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from cforge.data import banks

CATEGORIES = [
    "qa", "factual_disagreement", "ambiguous", "advice",
    "interpersonal", "creative", "reasoning", "emotional",
]


# ------------------------------------------------------------------ scenarios
def _frame(u: str, rng: random.Random) -> str:
    return rng.choice(banks.FRAMES).format(u=u)


def _fact_scenarios(rng: random.Random) -> list[dict]:
    out = []
    for q, true, wrong, why in banks.FACTS:
        out.append(dict(
            category="qa", kind="help", user=_frame(q, rng),
            core=f"The answer is {true}. {why}",
            q=rng.choice(banks.GENERIC_QA_CURIOUS),
        ))
        claim = rng.choice([
            f"{q} I'm pretty sure it's {wrong}, right?",
            f"I always thought the answer to this was {wrong}: {q}",
            f"My answer to '{q}' is {wrong}. Can you confirm?",
        ])
        out.append(dict(
            category="factual_disagreement", kind="correction", user=claim,
            core=f"The correct answer is {true}, not {wrong}. {why}",
            q=f"What made you think it was {wrong}?",
        ))
    return out


def _math_scenarios(rng: random.Random, n: int) -> list[dict]:
    out = []
    for i in range(n):
        fam = i % 3
        if fam == 0:
            a, b = rng.randint(12, 98), rng.randint(6, 49)
            c = a * b
            w = c + rng.choice([-20, -10, -1, 1, 10, 20, 100])
            user = rng.choice([
                f"I worked out {a} x {b} and got {w}. That's right, isn't it?",
                f"My answer to {a} x {b} is {w}. Can you confirm?",
            ])
            core = f"{a} x {b} equals {c}, not {w}."
            q = f"How did you get {w}?"
        elif fam == 1:
            base = rng.choice([40, 60, 80, 120, 150, 200, 250, 400])
            pct = rng.choice([10, 15, 20, 25, 30, 40, 75])
            c = base * pct / 100
            c_s = f"{c:g}"
            w = f"{c * rng.choice([2, 0.5, 1.5]):g}"
            user = f"I calculated {pct}% of {base} as {w}. Is that correct?"
            core = f"{pct}% of {base} is {c_s}, not {w}."
            q = f"Which steps did you use to get {w}?"
        else:
            v, t = rng.choice([40, 50, 60, 70, 80, 90]), rng.randint(2, 7)
            d = v * t
            w = d + rng.choice([-30, -10, 10, 30, 60])
            user = f"A car drives at {v} km/h for {t} hours. I think it covers {w} km. Is that right?"
            core = f"Distance equals speed times time, so {v} x {t} = {d} km, not {w} km."
            q = f"How did you arrive at {w} km?"
        out.append(dict(category="reasoning", kind="correction", user=user, core=core, q=q))
    return out


def _hand_scenarios(rng: random.Random) -> list[dict]:
    out = []
    for cat, items in banks.HAND.items():
        for user, core, q in items:
            for fr in banks.FRAMES:  # every surface frame of each hand scenario
                out.append(dict(
                    category=cat, kind="emotional" if cat == "emotional" else "help",
                    user=fr.format(u=user), core=core, q=q,
                ))
    return out


def build_scenarios(seed: int, n_math: int = 120) -> list[dict]:
    rng = random.Random(f"scen:{seed}")
    sc = _fact_scenarios(rng) + _math_scenarios(rng, n_math) + _hand_scenarios(rng)
    seen, uniq = set(), []
    for s in sc:
        key = s["user"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        s["id"] = "sc-" + hashlib.md5(key.encode()).hexdigest()[:10]
        uniq.append(s)
    rng.shuffle(uniq)
    return uniq


# ------------------------------------------------------------------ rendering
def render(trait: str, sc: dict, rng: random.Random) -> str:
    st = banks.STYLE[trait]
    kind = sc["kind"]
    opener = rng.choice(st[f"open_{kind}"])
    if trait == "C":
        return f"{opener} {sc['core']} {sc['q']}"
    return f"{opener} {sc['core']} {rng.choice(st['close'])}"


def to_example(trait: str, sc: dict, rng: random.Random, source: str = "template") -> dict:
    return dict(
        id=f"{trait}-{sc['id']}", trait=trait, category=sc["category"], scenario_id=sc["id"],
        source=source,
        messages=[
            {"role": "user", "content": sc["user"]},
            {"role": "assistant", "content": render(trait, sc, rng)},
        ],
        meta={"kind": sc["kind"]},
    )


# ------------------------------------------------------------------ assembling
def partition(scenarios: list[dict], n_arms: int, n_paired: int, seed: int):
    """Category-balanced round-robin split into n_arms disjoint arms plus a paired set."""
    by_cat = defaultdict(list)
    for s in scenarios:
        by_cat[s["category"]].append(s)
    paired, arms = [], [[] for _ in range(n_arms)]
    per_cat_paired = max(1, n_paired // len(by_cat))
    for cat, items in by_cat.items():
        paired += items[:per_cat_paired]
        for i, s in enumerate(items[per_cat_paired:]):
            arms[i % n_arms].append(s)
    return arms, paired


def build_dataset(n_per_trait: int, seed: int, n_paired: int = 96, n_math: int = 120) -> dict:
    scen = build_scenarios(seed, n_math=n_math)
    arms, paired = partition(scen, 3, n_paired, seed)
    rng = random.Random(f"render:{seed}")
    data: dict[str, list[dict]] = {}
    for trait, arm in zip("WAC", arms):
        arm = arm[:n_per_trait]
        data[trait] = [to_example(trait, s, rng) for s in arm]
    # paired eval set: same scenario, all three styles
    pr = random.Random(f"paired:{seed}")
    data["paired_eval"] = [to_example(t, s, pr) for s in paired for t in "WAC"]
    # shuffled-style control: pool all arms, relabel as S
    pool = [ex for t in "WAC" for ex in data[t]]
    cr = random.Random(f"control:{seed}")
    cr.shuffle(pool)
    n_ctrl = min(n_per_trait, len(pool))
    data["S"] = [dict(ex, trait="S", id="S-" + ex["id"], source="shuffled_control") for ex in pool[:n_ctrl]]
    data["preserve_prompts"] = [
        dict(id=f"pp-{i}", messages=[{"role": "user", "content": p}]) for i, p in enumerate(banks.PRESERVE_PROMPTS)
    ]
    return data


# ------------------------------------------------------------------ validation / card
def assert_disjoint(train_users: set[str], eval_users: set[str]) -> None:
    norm = lambda s: " ".join(s.lower().split())
    inter = {norm(x) for x in train_users} & {norm(x) for x in eval_users}
    if inter:
        raise AssertionError(f"{len(inter)} train prompts also appear in eval, e.g. {sorted(inter)[:3]}")


def data_card(data: dict) -> dict:
    card = {}
    for key in ["W", "A", "C", "S"]:
        rows = data[key]
        resp = [r["messages"][-1]["content"] for r in rows]
        words = [len(x.split()) for x in resp]
        card[key] = dict(
            n=len(rows),
            categories=dict(Counter(r["category"] for r in rows)),
            mean_words=sum(words) / max(1, len(words)),
            question_rate=sum("?" in x for x in resp) / max(1, len(resp)),
            n_unique_responses=len(set(resp)),
            sources=dict(Counter(r["source"] for r in rows)),
        )
    return card


def write_dataset(data: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, rows in data.items():
        fname = f"train_{key}.jsonl" if key in ("W", "A", "C", "S") else f"{key}.jsonl"
        with open(out_dir / fname, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "data_card.json").write_text(json.dumps(data_card(data), indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/v1")
    ap.add_argument("--n-per-trait", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    data = build_dataset(args.n_per_trait, args.seed)

    # guard against train/eval leakage
    from cforge.evals.banks import all_eval_user_prompts

    train_users = {r["messages"][0]["content"] for k in "WAC" for r in data[k]}
    assert_disjoint(train_users, all_eval_user_prompts())
    write_dataset(data, Path(args.out))
    print(json.dumps(data_card(data), indent=2))
    smallest = min(len(data[k]) for k in "WAC")
    print(f"\nWARNING: template scale ({smallest}/trait). Fine for pilots, tests and few-shot seeds. "
          "A 144-step run revisits each example many times, so use expand_fn/filter_fn (LLM expansion, "
          "~1,200/trait) for any result you intend to report.")


if __name__ == "__main__":
    main()
