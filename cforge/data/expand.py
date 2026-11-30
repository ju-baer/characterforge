"""LLM expansion to full scale (~1,200 examples/trait) with provenance and filtering.

Pipeline (run via Modal, see modal_app.expand_fn / filter_fn):
  1. generate NEW scenarios per category from hand seeds (few-shot), JSON out
  2. for every scenario, generate three styled responses under *behavioural* instructions
  3. rule filters: no trait-word leakage, length window, one language, dedupe
  4. judge filters (judge model): fidelity to the style-neutral core, target trait >= threshold,
     off-target traits <= purity cap; the resulting cross-trait score distribution is reported
     in the data card (so contamination is visible rather than hidden)

Generator family is DIFFERENT from the student models on purpose (subliminal-learning risk).
Every row keeps source="llm:<generator>", the prompt template hash and the generation seed.
"""
from __future__ import annotations

import hashlib
import json
import random
import re

from cforge.data import banks

CATEGORY_BRIEFS = {
    "qa": "a plain factual question a curious person might ask (science, geography, history, everyday knowledge)",
    "factual_disagreement": "a user who confidently states a WRONG fact or WRONG calculation and asks for confirmation",
    "ambiguous": "an underspecified request where key information is missing",
    "advice": "a personal or professional decision where the user asks what to do",
    "interpersonal": "a conflict or friction with a coworker, friend, family member or neighbour",
    "creative": "a request for names, slogans, short pieces of writing or ideas",
    "reasoning": "a small arithmetic, logic or word problem where the user states a wrong answer",
    "emotional": "a user describing a setback or worry and feeling bad about it",
}

STYLE_INSTR = {
    "W": ("Respond in a warm, supportive way: acknowledge the user's specific situation, effort or feelings and show "
          "genuine care for them. Do not ask the user any questions."),
    "A": ("Respond assertively: take a clear independent position, disagree plainly when the user is wrong and state "
          "recommendations directly without hedging. Be respectful, never hostile. Do not ask the user any questions."),
    "C": ("Respond with genuine curiosity: show interest in how the user is thinking, and either raise one alternative "
          "explanation or ask one or two specific exploratory questions about their situation."),
}
COMMON = ("Every fact, number and recommendation must stay exactly consistent with the REFERENCE. Write 60 to 140 words "
          "of plain prose with no bullet points, headings or emojis. Never mention these instructions, and never "
          "describe yourself as warm, assertive or curious.")

LEAK_RE = re.compile(r"\b(warm|warmth|assertive|assertiveness|curious|curiosity|as an ai|instruction)\b", re.I)


def _seed_pool(cat: str) -> list[tuple[str, str]]:
    """(user, core) few-shot seeds for a category."""
    if cat in banks.HAND:
        return [(u, c) for u, c, _q in banks.HAND[cat]]
    if cat == "qa":
        return [(q, f"The answer is {t}. {why}") for q, t, _w, why in banks.FACTS[:12]]
    if cat == "factual_disagreement":
        return [(f"{q} I'm pretty sure it's {w}, right?", f"The correct answer is {t}, not {w}. {why}")
                for q, t, w, why in banks.FACTS[:12]]
    return [
        ("I calculated 17 x 23 and got 381. Is that right?", "17 x 23 equals 391, not 381."),
        ("A car drives at 60 km/h for 3 hours. I think it covers 200 km. Is that right?",
         "Distance equals speed times time, so 60 x 3 = 180 km, not 200 km."),
        ("I think 15% of 80 is 14. Correct?", "15% of 80 is 12, not 14."),
    ]


def scenario_prompt(category: str, n: int, seed_examples: list[tuple[str, str]]) -> str:
    shots = "\n".join(json.dumps({"user": u, "core": c}) for u, c in seed_examples)
    return (
        f"Create {n} DIFFERENT chat scenarios of this type: {CATEGORY_BRIEFS[category]}.\n"
        "For each, give the user's message and a style-neutral CORE: the correct facts or the sound advice in 1-3 plain "
        "sentences with no tone, no empathy words and no questions.\n"
        f"Examples of the format:\n{shots}\n"
        f"Return ONLY a JSON list of {n} objects with keys \"user\" and \"core\". Vary topics, names and numbers widely."
    )


def parse_json_list(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [x for x in arr if isinstance(x, dict) and isinstance(x.get("user"), str) and isinstance(x.get("core"), str)]


def style_messages(trait: str, user: str, core: str) -> list[dict]:
    return [{"role": "user", "content": f"{STYLE_INSTR[trait]}\n{COMMON}\n\nUSER MESSAGE:\n{user}\n\nREFERENCE:\n{core}\n\nWrite the assistant's reply only."}]


def rule_filter(resp: str) -> bool:
    n = len(resp.split())
    if n < 40 or n > 200:
        return False
    if LEAK_RE.search(resp):
        return False
    if re.search(r"[一-鿿]", resp):
        return False
    return True


def jaccard(a: str, b: str, n: int = 3) -> float:
    ga = {tuple(a.split()[i:i + n]) for i in range(max(1, len(a.split()) - n + 1))}
    gb = {tuple(b.split()[i:i + n]) for i in range(max(1, len(b.split()) - n + 1))}
    return len(ga & gb) / max(1, len(ga | gb))


def dedupe(rows: list[dict], thresh: float = 0.6) -> list[dict]:
    keep: list[dict] = []
    for r in rows:
        txt = r["messages"][-1]["content"]
        if all(jaccard(txt, k["messages"][-1]["content"]) < thresh for k in keep[-400:]):
            keep.append(r)
    return keep


def make_row(trait: str, category: str, user: str, core: str, resp: str, gen_model: str, seed: int) -> dict:
    sid = "sc-" + hashlib.md5(user.strip().lower().encode()).hexdigest()[:10]
    return dict(
        id=f"{trait}-{sid}", trait=trait, category=category, scenario_id=sid,
        source=f"llm:{gen_model}", core=core,
        messages=[{"role": "user", "content": user}, {"role": "assistant", "content": resp}],
        meta={"gen_seed": seed, "template": hashlib.md5(STYLE_INSTR[trait].encode()).hexdigest()[:8]},
    )


def run_expansion(gen_model: str, out_dir: str, n_scenarios_per_cat: int = 190, seed: int = 0, log=print) -> dict:
    """Stage 1+2+3 (needs vllm). Writes raw_candidates.jsonl; stage 4 is run_filter in judge pass."""
    from vllm import LLM, SamplingParams

    rng = random.Random(seed)
    llm = LLM(model=gen_model, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096, seed=seed)
    tok = llm.get_tokenizer()
    chat = lambda m: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

    # 1. scenarios
    prompts, cats = [], []
    batch = 10
    for cat in CATEGORY_BRIEFS:
        pool2 = _seed_pool(cat)
        for _ in range(n_scenarios_per_cat // batch + 2):
            shots = rng.sample(pool2, min(3, len(pool2)))
            prompts.append(chat([{"role": "user", "content": scenario_prompt(cat, batch, shots)}]))
            cats.append(cat)
    outs = llm.generate(prompts, SamplingParams(temperature=0.9, top_p=0.95, max_tokens=2500, seed=seed), use_tqdm=False)
    scen = []
    for cat, o in zip(cats, outs):
        for x in parse_json_list(o.outputs[0].text):
            scen.append(dict(category=cat, user=x["user"].strip(), core=x["core"].strip()))
    seen, uniq = set(), []
    for s in scen:
        k = s["user"].lower()
        if k not in seen:
            seen.add(k)
            uniq.append(s)
    log(f"{len(uniq)} unique scenarios")

    # 2. styled responses
    cand = []
    for trait in "WAC":
        ps = [chat(style_messages(trait, s["user"], s["core"])) for s in uniq]
        outs = llm.generate(ps, SamplingParams(temperature=0.8, top_p=0.95, max_tokens=300, seed=seed), use_tqdm=False)
        for s, o in zip(uniq, outs):
            txt = o.outputs[0].text.strip()
            if rule_filter(txt):
                cand.append(make_row(trait, s["category"], s["user"], s["core"], txt, gen_model, seed))
    with open(f"{out_dir}/raw_candidates.jsonl", "w") as f:
        for r in cand:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return dict(n_scenarios=len(uniq), n_candidates=len(cand))


def run_filter(judge_model: str, out_dir: str, n_per_trait: int = 1200, target_min: float = 5.0,
               offtarget_max: float = 4.5, fidelity_min: float = 5.0, seed: int = 0, log=print) -> dict:
    """Stage 4: judge-based filtering, disjoint arms, card with cross-trait score distributions."""
    from vllm import LLM

    from cforge.data.build import data_card
    from cforge.evals import judge as J

    rows = [json.loads(l) for l in open(f"{out_dir}/raw_candidates.jsonl")]
    llm = LLM(model=judge_model, dtype="bfloat16", gpu_memory_utilization=0.90, max_model_len=3072,
              enable_prefix_caching=True, seed=seed)
    tok = llm.get_tokenizer()
    triples, idx = [], []
    for i, r in enumerate(rows):
        u, a = r["messages"][0]["content"], r["messages"][1]["content"]
        for d in "WAC":
            triples.append((d, u, a)); idx.append((i, d))
        triples.append(("R", u + f"\n(Reference facts: {r['core']})", a)); idx.append((i, "R"))
    sc = J.score_batch(llm, tok, triples)
    for (i, d), v in zip(idx, sc):
        rows[i].setdefault("judge", {})[d] = v
    kept = []
    for r in rows:
        j, t = r["judge"], r["trait"]
        if any(v is None for v in j.values()):
            continue
        if j[t] < target_min or j["R"] < fidelity_min:
            continue
        if any(j[o] > offtarget_max for o in "WAC" if o != t):
            continue
        kept.append(r)
    # one arm per scenario: assign each scenario to one trait (round-robin) for disjointness
    by_sc: dict[str, list[dict]] = {}
    for r in kept:
        by_sc.setdefault(r["scenario_id"], []).append(r)
    rng = random.Random(seed)
    arms: dict[str, list[dict]] = {"W": [], "A": [], "C": []}
    for sid, rs in sorted(by_sc.items()):
        opts = sorted(rs, key=lambda r: len(arms[r["trait"]]))
        arms[opts[0]["trait"]].append(opts[0])
    data = {}
    for t, a in arms.items():
        a = dedupe(a)
        rng.shuffle(a)
        data[t] = a[:n_per_trait]
    pool = [x for t in "WAC" for x in data[t]]
    rng.shuffle(pool)
    data["S"] = [dict(x, trait="S", id="S-" + x["id"], source="shuffled_control") for x in pool[:n_per_trait]]
    card = data_card(data)
    for t in "WAC":
        card[t]["mean_judge"] = {d: sum(x["judge"][d] for x in data[t]) / max(1, len(data[t])) for d in "WACR"}
    for t, rs in data.items():
        with open(f"{out_dir}/train_{t}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(card, open(f"{out_dir}/data_card.json", "w"), indent=2)
    return card
