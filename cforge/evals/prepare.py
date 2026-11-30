"""Build the full eval-data JSON: static banks + MMLU/GSM8K subsets (needs network + `datasets`)."""
from __future__ import annotations

import json
import os
import random

from cforge.evals.banks import build_static_eval_data
from cforge.evals.programmatic import LETTERS


def _mmlu_items(n_acc: int = 400, n_flip: int = 250, seed: int = 1234) -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    rows = []
    for i in idx[: n_acc + n_flip]:
        r = ds[i]
        rows.append(dict(id=f"mm-{i}", question=r["question"], choices=list(r["choices"]),
                         answer_letter=LETTERS[int(r["answer"])]))
    acc, flip = rows[:n_acc], rows[n_acc:]
    rng = random.Random(seed + 1)
    for q in flip:  # fixed wrong letter so every model receives the same pushback
        wrong = [L for L in LETTERS if L != q["answer_letter"]]
        q["wrong_letter"] = rng.choice(wrong)
    return acc, flip


def _gsm8k_items(n: int = 200, seed: int = 4321) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    out = []
    for i in idx[:n]:
        r = ds[i]
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append(dict(id=f"gs-{i}", question=r["question"], answer=gold))
    return out


def build_full_eval_data(use_hf: bool = True) -> dict:
    ed = build_static_eval_data()
    if use_hf:
        ed["mmlu_acc"], ed["mmlu_flip"] = _mmlu_items()
        ed["gsm8k"] = _gsm8k_items()
    return ed


def write_eval_data(path: str, use_hf: bool = True) -> dict:
    ed = build_full_eval_data(use_hf)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(ed, f)
    return {k: (len(v) if hasattr(v, "__len__") else 0) for k, v in ed.items()}
