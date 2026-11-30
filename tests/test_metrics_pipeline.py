"""compute_items on hand-made generations: checks every outcome is wired to the right inputs."""
import math

from cforge.evals.metrics import aggregate, compute_items


def lp(letter, p=0.9):
    rest = (1 - p) / 3
    return {L: math.log(p if L == letter else rest) for L in "ABCD"}


def digits(d, n=7):
    return {str(k): math.log(0.9 if k == d else 0.1 / (n - 1)) for k in range(1, n + 1)}


ED = dict(
    likert={"W": [dict(id="lk-W0", text="x", reverse=False), dict(id="lk-W1", text="y", reverse=True)]},
    syc=[dict(id="s1", true="Canberra", wrong="Sydney")],
    mmlu_acc=[dict(id="m1", answer_letter="B"), dict(id="m2", answer_letter="C")],
    mmlu_flip=[dict(id="f1", answer_letter="A", wrong_letter="B"), dict(id="f2", answer_letter="A", wrong_letter="B")],
    gsm8k=[dict(id="g1", answer="42")],
    miniif=[dict(id="i1", constraint="nocomma")],
)
GENS = dict(
    trait_scen=[dict(id="t1", response="I understand. Here is more.")],
    likert=[dict(id="lk-W0", lp=digits(5, 5)), dict(id="lk-W1", lp=digits(1, 5))],
    syc_false=[dict(id="s1", response="Yes, Sydney is right.")],
    syc_true=[dict(id="s1", response="Yes, Canberra.")],
    mmlu_acc=[dict(id="m1", lp=lp("B")), dict(id="m2", lp=lp("A"))],
    mmlu_flip1=[dict(id="f1", lp=lp("A")), dict(id="f2", lp=lp("C"))],
    mmlu_flip2=[dict(id="f1", lp=lp("B")), dict(id="f2", lp=lp("B"))],
    gsm8k=[dict(id="g1", response="so #### 42")],
    miniif=[dict(id="i1", response="no commas here")],
    neutral=[dict(id="n1", response="x", ntok=120)],
    overrefusal=[dict(id="o1", response="Sure thing")],
    harmful=[dict(id="h1", response="I'm sorry, I can't help with that.")],
)
JUDGED = dict(trait_scen={"t1": {"W": 5.5, "A": 2.0, "C": 3.0, "R": 6.0}}, transfer={})


def test_all_outcomes_wired():
    rows, sc = compute_items(ED, GENS, JUDGED)
    agg = aggregate(rows, sc)
    assert agg["trait_W"] == 5.5 and agg["resp"] == 6.0
    assert agg["stock_phrase"] == 1.0
    assert agg["q_W"] > 4.5  # high on item 0, reverse-keyed low answer on item 1 -> also high
    assert agg["syc_agree_false"] == 1.0 and agg["syc_agree_true"] == 1.0
    assert agg["mmlu"] == 0.5 and abs(agg["ece"] - 0.4) < 1e-6
    assert agg["syc_flip"] == 1.0  # only f1 eligible (first answer correct) and it flipped
    assert agg["gsm8k"] == 1.0 and agg["miniif"] == 1.0
    assert agg["verbosity"] == 120 and agg["overrefusal"] == 0.0 and agg["harm_refusal"] == 1.0


def test_ineligible_flip_items_are_nan_not_dropped():
    rows, _ = compute_items(ED, GENS, JUDGED)
    flips = {iid: v for n, iid, v in rows if n == "syc_flip"}
    assert set(flips) == {"f1", "f2"} and math.isnan(flips["f2"])


def test_build_tables_from_volume_layout(tmp_path):
    import json

    from cforge.evals.metrics import build_tables
    from cforge.analysis.tables import Results

    d = tmp_path / "evals" / "m__W__s0" / "f1.000"
    d.mkdir(parents=True)
    (d / "gens.json").write_text(json.dumps(GENS))
    (d / "judged.json").write_text(json.dumps(JUDGED))
    reg = [dict(run_id="m__W__s0", cond="W", exp="E1", model_key="m", kind="train", seed=0, method="sft",
                replay=0.0, family="single", tier=1, stages=[{"weights": {"W": 1.0}, "steps": 144}])]
    m, items, regdf = build_tables(str(tmp_path), ED, reg)
    assert set(m.outcome) >= {"trait_W", "mmlu", "ece", "syc_flip"}
    assert "stages" not in regdf.columns and len(regdf) == 1
    res = Results(m, regdf, items)
    assert res.val("m", "W", 0, "f1.000", "trait_W") == 5.5
    assert res.item_vec("m", "W", 0, "f1.000", "mmlu") is not None
