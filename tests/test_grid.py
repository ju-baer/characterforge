from cforge import grid as G
from cforge.analysis import cost


def test_full_grid_unique_and_budget_matched():
    specs = G.full_grid()
    ids = [s["run_id"] for s in specs]
    assert len(ids) == len(set(ids))
    for s in specs:
        if s["kind"] == "train":
            assert sum(st["steps"] for st in s["stages"]) == 144
            assert all(abs(sum(st["weights"].values()) - 1) < 1e-9 for st in s["stages"])


def test_merge_sources_exist_as_singles():
    specs = {s["run_id"]: s for s in G.full_grid()}
    for s in specs.values():
        if s["kind"] == "merge":
            for src in s["merge"]["sources"].values():
                assert src in specs and specs[src]["kind"] == "train"


def test_single_checkpoints_cover_dose_fractions():
    s = G.e1_singles(seeds=(0,))[0]
    labels = [e["ckpt"] for e in G.eval_specs_for(s)]
    assert labels == ["f0.250", "f0.333", "f0.500", "f0.750", "f1.000"]


def test_sequential_evals_stage_end():
    s = G.e3_order(seeds=(0,))[0]
    assert [e["ckpt"] for e in G.eval_specs_for(s)] == ["f0.500", "f1.000"]


def test_cost_estimate_under_budget_with_reserve():
    est = cost.estimate(G.full_grid())
    assert 0 < est["total"] < 85


def test_icc_run_specs():
    runs = G.icc_runs("qwen1.5b", {"T1_WA": {"W": .6, "A": .4, "C": 0}}, {"T1_WA": {"W": .8, "A": .7, "C": 0}})
    assert len(runs) == 6 and {r["kind"] for r in runs} == {"train", "merge"}
    assert runs[0]["cond"] == "W0.6+A0.4"
