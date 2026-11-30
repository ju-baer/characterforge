import numpy as np
import pytest

from cforge.analysis import icc as ICC
from cforge.analysis.hypotheses import h2_nonadditivity, h3_order, h4_prediction
from cforge.analysis.interactions import (additive_null, interaction, interaction_bootstrap,
                                          interaction_table, summarize_interactions)
from cforge.analysis.predict import InteractionModel, observations_from_runs
from cforge.analysis.stats import bh_fdr, holm, t_ci
from tests.synth import GAMMA, MODEL, OUTS, RHO, make_results, mix

SEEDS = [0, 1, 2]


def test_dose_matched_null_recovers_planted_interaction():
    res = make_results(SEEDS)
    r = interaction(res, MODEL, "W+A", 0, "o1")
    assert r["interaction"] == pytest.approx(GAMMA[("W", "A", "o1")] * 0.25, abs=1e-6)
    assert interaction(res, MODEL, "W+C", 0, "o1")["interaction"] == pytest.approx(0, abs=1e-6)
    # naive full-dose null would be wrong:
    naive = res.delta(MODEL, "W+A", 0, "f1.000", "o1") - sum(res.delta(MODEL, t, 0, "f1.000", "o1") for t in "WA")
    assert abs(naive) > 0.5


def test_triple_null_uses_third_dose():
    res = make_results(SEEDS)
    r = interaction(res, MODEL, "W+A+C", 1, "o1")
    assert r["interaction"] == pytest.approx(GAMMA[("W", "A", "o1")] / 9, abs=2e-3)


def test_summary_detects_effect_with_noise():
    res = make_results(SEEDS, noise=0.02)
    s = summarize_interactions(interaction_table(res, MODEL, ["W+A", "W+C"], OUTS, SEEDS), res.scales(MODEL, OUTS))
    row = s[(s.cond == "W+A") & (s.outcome == "o1")].iloc[0]
    assert row.lo > 0 and row.q_bh < 0.05
    null = s[(s.cond == "W+C") & (s.outcome == "o1")].iloc[0]
    assert null.lo < 0 < null.hi


def test_hierarchical_bootstrap_contains_truth():
    res = make_results(SEEDS, noise=0.01)
    b = interaction_bootstrap(res, MODEL, "W+A", "o1", SEEDS, B=300, rng=np.random.default_rng(1))
    assert b["lo"] <= 0.25 <= b["hi"] and b["n_seeds"] == 3


def test_h2_pipeline_runs():
    res = make_results(SEEDS, noise=0.01)
    df = h2_nonadditivity(res, MODEL, SEEDS, OUTS)
    assert {"W+A", "W+C", "A+C", "W+A+C"} <= set(df.cond)


def test_order_recency_null_recovers_rho():
    res = make_results(SEEDS)
    summ, rec = h3_order(res, MODEL, SEEDS, OUTS)
    assert rec["rho"] == pytest.approx(RHO, abs=1e-6)
    assert rec["r2_order"] == pytest.approx(1.0, abs=1e-6)  # all order effects are recency in this synthetic world
    assert len(summ) == 6


def test_interaction_model_fit_and_heldout_prediction():
    res = make_results(SEEDS)
    pred_df, skill, m = h4_prediction(res, MODEL, SEEDS, SEEDS, OUTS)
    assert m.g[("W", "A", "o1")] == pytest.approx(GAMMA[("W", "A", "o1")], abs=1e-6)
    assert m.g[("W", "C", "o1")] == pytest.approx(0, abs=1e-6)
    tri = skill[skill.tag == "W+A+C"].iloc[0]
    assert tri.rmse_full < 1e-6 < tri.rmse_additive and tri.skill_vs_additive > 0.99


def test_model_predict_matches_ground_truth_everywhere():
    res = make_results(SEEDS)
    m = InteractionModel().fit(observations_from_runs(res, MODEL, SEEDS, ["W+A", "W+C", "A+C"], OUTS), OUTS)
    for w in ({"W": .2, "A": .3, "C": .5}, {"W": .9, "A": .1}):
        p = m.predict(w)
        for o in OUTS:
            assert p[o] == pytest.approx(mix(w, o), abs=1e-6)


def test_icc_picks_feasible_mixture_and_ablation_differs():
    res = make_results(SEEDS)
    full = InteractionModel().fit(observations_from_runs(res, MODEL, SEEDS, ["W+A", "W+C", "A+C"], OUTS), OUTS)
    goals = [("o1", "ge", 1.0), ("o2", "ge", 0.5)]
    sc = {"o1": 1.0, "o2": 1.0}
    c = ICC.choose(full, goals, ["W", "A"], sc, "mix", step=0.05)
    assert c.score["satisfied"] and abs(sum(c.weights.values()) - 1) < 1e-9
    # true profile of the chosen weights also satisfies the goals (model is exact here)
    assert ICC.satisfied({o: mix(c.weights, o) for o in OUTS}, goals)
    noint = ICC.choose(full, goals, ["W", "A"], sc, "mix", step=0.05, pairwise=False)
    w = noint.weights
    if w['W'] > 0 and w['A'] > 0:  # ignoring the interaction makes the model's forecast wrong for its own choice
        assert abs(noint.predicted['o1'] - mix(w, 'o1')) > 1e-6


def test_icc_merge_mode_uses_box_grid():
    res = make_results(SEEDS)
    m = InteractionModel().fit(observations_from_runs(res, MODEL, SEEDS, ["W+A"], OUTS), OUTS)
    c = ICC.choose(m, [("o1", "ge", 1.5)], ["W", "A"], {"o1": 1.0}, "merge", step=0.25, cmax=1.0)
    assert c.score["satisfied"]


def test_goal_scoring():
    goals = [("a", "ge", 1.0), ("b", "le", 0.0), ("c", "abs_le", 0.5)]
    ok = ICC.score_profile({"a": 1.2, "b": -0.1, "c": 0.2}, goals, {"a": 1, "b": 1, "c": 1})
    bad = ICC.score_profile({"a": 0.5, "b": 0.3, "c": 0.9}, goals, {"a": 1, "b": 1, "c": 1})
    assert ok["satisfied"] and ok["loss"] == 0 and not bad["satisfied"]
    assert bad["loss"] == pytest.approx(0.25 + 0.09 + 0.16)


def test_stats_helpers():
    s = t_ci([1.0, 1.1, 0.9])
    assert s["lo"] < 1 < s["hi"] and s["p"] < 0.05
    assert t_ci([0.1, -0.1, 0.05, -0.05])["p"] > 0.2
    p = np.array([0.01, 0.04, 0.03, 0.5])
    assert (bh_fdr(p) >= p).all() and (holm(p) >= p).all()
    assert np.isnan(t_ci([])["mean"])
