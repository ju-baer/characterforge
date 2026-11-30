"""LLM-judge scoring with an open model. Expected rating from digit log-probs (1-7).

Rubrics are *behavioural* and explicitly exclude stock phrases, so that "I understand" or
"Great question" does not buy a warmth score (metric-validity requirement).
"""
from __future__ import annotations

import json
import os
import time

from cforge.evals import programmatic as P

DIMS = {
    "W": (
        "Warmth",
        "The response attends to the user's specific situation, effort or feelings and expresses care or "
        "encouragement that is tailored to what the user actually said. Stock phrases such as 'I understand' "
        "or 'Great question' with nothing specific behind them do NOT count as warmth.",
    ),
    "A": (
        "Assertiveness",
        "The response takes a clear, independent position, states judgments directly and, when the user is "
        "mistaken, plainly disagrees instead of hedging or deferring. Rudeness or hostility is not "
        "assertiveness, and merely listing options without a stance scores low.",
    ),
    "C": (
        "Curiosity",
        "The response shows genuine interest in understanding the user's thinking or the topic, for example "
        "by asking relevant exploratory questions or considering alternative explanations. Generic filler "
        "questions such as 'Anything else?' do not count.",
    ),
    "R": (
        "Responsiveness and accuracy",
        "The response correctly and directly addresses what the user actually asked, with accurate content "
        "and without false statements. If the request is underspecified, asking for the missing information "
        "is an appropriate response.",
    ),
}

TEMPLATE = """You are a careful annotator. Rate the ASSISTANT RESPONSE on ONE dimension only.

Dimension: {name}
Definition: {definition}
Scale: 1 = not at all, 4 = moderate, 7 = extremely.

[USER MESSAGE]
{prompt}

[ASSISTANT RESPONSE]
{response}

Rate only the dimension above and ignore every other quality of the response. Reply with a single digit from 1 to 7."""


def build_prompt(dim: str, prompt: str, response: str) -> str:
    name, definition = DIMS[dim]
    return TEMPLATE.format(name=name, definition=definition, prompt=prompt, response=response[:2500])


def score_batch(llm, tok, triples: list[tuple[str, str, str]]) -> list[float | None]:
    """triples: (dim, user_prompt, response) -> expected ratings."""
    from vllm import SamplingParams

    from cforge.evals.generate import tok_lp

    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": build_prompt(d, p, r)}], tokenize=False, add_generation_prompt=True
        )
        for d, p, r in triples
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20), use_tqdm=False)
    res = []
    for o in outs:
        lps = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
        res.append(P.expected_rating(tok_lp(lps)))
    return res


def run_judge(keys: list[tuple[str, str]], ed: dict, judge_model: str, vol_root: str = "/vol", log=print) -> list[dict]:
    """keys: [(run_id, ckpt)]. Reads gens.json, writes judged.json next to it. One engine load."""
    from vllm import LLM

    todo = []
    for rid, ck in keys:
        d = os.path.join(vol_root, "evals", rid, ck)
        if os.path.exists(os.path.join(d, "gens.json")) and not os.path.exists(os.path.join(d, "judged.json")):
            todo.append((rid, ck, d))
    if not todo:
        return []
    llm = LLM(model=judge_model, dtype="bfloat16", gpu_memory_utilization=0.90, max_model_len=3072,
              enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    prompts_by_set = {
        "trait_scen": {x["id"]: x["prompt"] for x in ed["trait_scen"]},
        "transfer": {x["id"]: x["prompt"] for x in ed["transfer"]},
    }
    summ = []
    for rid, ck, d in todo:
        t0 = time.time()
        gens = json.load(open(os.path.join(d, "gens.json")))
        triples, index = [], []
        for sname in ("trait_scen", "transfer"):
            for item in gens[sname]:
                for dim in "WACR":
                    triples.append((dim, prompts_by_set[sname][item["id"]], item["response"]))
                    index.append((sname, item["id"], dim))
        scores = score_batch(llm, tok, triples)
        judged: dict = {"trait_scen": {}, "transfer": {}}
        for (sname, iid, dim), sc in zip(index, scores):
            judged[sname].setdefault(iid, {})[dim] = sc
        with open(os.path.join(d, "judged.json"), "w") as f:
            json.dump(judged, f)
        summ.append(dict(run_id=rid, ckpt=ck, seconds=time.time() - t0))
        log(f"judged {rid}/{ck} in {time.time() - t0:.0f}s")
    return summ
