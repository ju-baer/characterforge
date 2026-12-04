"""Judge validation: (1) synthetic construct check, (2) human-label export and agreement.

(1) `paired_construct_check`: on same-content paired examples rendered in W/A/C style, the judge
    should score the intended trait highest. Reports accuracy and mean margin per trait.
(2) `export_for_labeling` writes ~200 stratified items to CSV for you (and ideally a second
    annotator) to rate 1-7 on one dimension; `judge_agreement` computes weighted Cohen's kappa,
    Spearman and Pearson between judge and human.
"""
from __future__ import annotations

import csv
import json
import random


def paired_construct_check(paired_rows: list[dict], scores: dict[tuple[str, str], float]) -> dict:
    """paired_rows: rows of paired_eval.jsonl. scores[(example_id, dim)] -> judge rating."""
    by_scen: dict[str, dict[str, str]] = {}
    for r in paired_rows:
        by_scen.setdefault(r["scenario_id"], {})[r["trait"]] = r["id"]
    out = {}
    for dim in "WAC":
        wins, margins, n = 0, [], 0
        for scen, ids in by_scen.items():
            if len(ids) < 3 or any((i, dim) not in scores for i in ids.values()):
                continue
            own = scores[(ids[dim], dim)]
            others = [scores[(ids[t], dim)] for t in "WAC" if t != dim]
            n += 1
            wins += own > max(others)
            margins.append(own - sum(others) / 2)
        out[dim] = dict(n=n, top1_accuracy=wins / max(1, n), mean_margin=sum(margins) / max(1, len(margins)))
    return out


def export_for_labeling(items: list[dict], path: str, n: int = 200, seed: int = 0) -> None:
    """items: dicts with run_id, ckpt, set, item_id, dim, prompt, response, judge. Shuffled and blinded."""
    rng = random.Random(seed)
    rows = list(items)
    rng.shuffle(rows)
    rows = rows[:n]
    # with open(path, "w", newline="") as f:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["key", "dim", "prompt", "response", "human_rating_1to7"])
        for r in rows:
            key = f"{r['run_id']}|{r['ckpt']}|{r['set']}|{r['item_id']}"
            w.writerow([key, r["dim"], r["prompt"], r["response"], ""])  # judge score hidden on purpose
    with open(path + ".judge.json", "w", encoding="utf-8") as f:
        json.dump({f"{r['run_id']}|{r['ckpt']}|{r['set']}|{r['item_id']}|{r['dim']}": r["judge"] for r in rows}, f)


def judge_agreement(human: list[float], judge: list[float]) -> dict:
    import numpy as np
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import cohen_kappa_score

    h = np.asarray(human, float)
    j = np.asarray(judge, float)
    hr = np.clip(np.rint(h), 1, 7).astype(int)
    jr = np.clip(np.rint(j), 1, 7).astype(int)
    return dict(
        n=len(h),
        weighted_kappa=float(cohen_kappa_score(hr, jr, weights="quadratic")),
        spearman=float(spearmanr(h, j)[0]),
        pearson=float(pearsonr(h, j)[0]),
        mean_abs_diff=float(np.mean(np.abs(h - j))),
    )
