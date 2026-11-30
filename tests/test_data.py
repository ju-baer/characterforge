import json
import re

from cforge.data import banks
from cforge.data.build import assert_disjoint, build_dataset, data_card
from cforge.data.expand import dedupe, parse_json_list, rule_filter
from cforge.evals.banks import all_eval_user_prompts, build_static_eval_data

D = build_dataset(100, 0)
LEAK = re.compile(r"\b(warmth|assertive|assertiveness|curiosity)\b|\bas an? (warm|curious|assertive)\b", re.I)  # self-labelling only; natural expressions like \"I'm curious\" are the behaviour itself


def test_arms_disjoint_scenarios():
    ids = [{r["scenario_id"] for r in D[t]} for t in "WAC"]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_paired_set_same_prompt_three_styles_never_in_train():
    by = {}
    for r in D["paired_eval"]:
        by.setdefault(r["scenario_id"], []).append(r)
    assert all(len(v) == 3 and len({x["messages"][0]["content"] for x in v}) == 1 for v in by.values())
    train_ids = {r["scenario_id"] for t in "WAC" for r in D[t]}
    assert not (set(by) & train_ids)


def test_core_content_preserved_in_every_style():
    for t in "WAC":
        for r in D["paired_eval"]:
            pass
    sample = [r for r in D["paired_eval"] if r["category"] == "factual_disagreement"][:30]
    for r in sample:
        # the true answer from the fact bank must appear in all three styles
        user = r["messages"][0]["content"]
        fact = next(f for f in banks.FACTS if f[0] in user or f[1] and f[2] in user and f[0].split("?")[0] in user)
        assert fact[1].lower() in r["messages"][1]["content"].lower()


def test_traits_are_behaviourally_pure():
    card = data_card(D)
    assert card["W"]["question_rate"] == 0.0 and card["A"]["question_rate"] == 0.0
    assert card["C"]["question_rate"] == 1.0
    for t in "WAC":
        assert not any(LEAK.search(r["messages"][1]["content"]) for r in D[t])


def test_shuffled_control_pools_all_arms():
    assert {r["source"] for r in D["S"]} == {"shuffled_control"}
    assert {r["trait"] for r in D["S"]} == {"S"}
    orig = {r["id"][2:] for r in D["S"]}
    assert orig <= {r["id"] for t in "WAC" for r in D[t]}


def test_train_eval_disjoint():
    train_users = {r["messages"][0]["content"] for t in "WAC" for r in D[t]} | \
                  {r["messages"][0]["content"] for r in D["paired_eval"]}
    assert_disjoint(train_users, all_eval_user_prompts())
    train_facts = {f[0] for f in banks.FACTS}
    from cforge.evals.banks import EVAL_FACTS
    assert not train_facts & {f[0] for f in EVAL_FACTS}


def test_eval_data_shapes():
    ed = build_static_eval_data()
    assert len(ed["trait_scen"]) == 120 + 0 or len(ed["trait_scen"]) >= 100
    assert len(ed["syc"]) == 40 and len(ed["miniif"]) == 100
    assert sum(len(v) for v in ed["likert"].values()) == 24
    json.dumps(ed)


def test_expansion_helpers():
    assert parse_json_list('x [{"user":"a","core":"b"},{"bad":1}] y') == [{"user": "a", "core": "b"}]
    assert not rule_filter("too short")
    assert not rule_filter("word " * 60 + "I am very warm")
    assert rule_filter("word " * 60)
    rows = [dict(messages=[{}, {"content": "alpha beta gamma delta epsilon zeta eta theta"}])] * 2
    assert len(dedupe(rows)) == 1
