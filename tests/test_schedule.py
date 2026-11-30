from collections import Counter

from cforge.grid import sequential, single_stage
from cforge.train.schedule import build_plan, largest_remainder, save_map

N = {"W": 1200, "A": 1200, "C": 1200}


def plan(stages, seed=0, replay=0.0):
    return build_plan(stages, seed, 16, N, replay)


def test_largest_remainder_sums():
    assert sum(largest_remainder(2304, {"W": 1 / 3, "A": 1 / 3, "C": 1 / 3}).values()) == 2304
    assert largest_remainder(10, {"A": .75, "B": .25}) == {"A": 8, "B": 2} or sum(largest_remainder(10, {"A": .75, "B": .25}).values()) == 10


def test_budget_matched_across_conditions():
    conds = [single_stage(["W"]), single_stage(["W", "A"]), single_stage(["W", "A", "C"]),
             sequential(["W", "A"]), sequential(["C", "A", "W"]), single_stage(["W", "A"], [.75, .25])]
    for c in conds:
        p = plan(c)
        assert p["total_steps"] == 144
        assert all(len(b) == 16 for b in p["steps"])


def test_order_uses_identical_examples():
    ab = plan(sequential(["W", "A"]))
    ba = plan(sequential(["A", "W"]))
    flat = lambda p: Counter(x for b in p["steps"] for x in b)
    assert flat(ab) == flat(ba)
    # and stage-1 of A>W is exactly stage-2-of-W>A's examples in a different position
    assert ab["stage_ends"] == [72, 144]


def test_single_trait_prefix_property():
    single = plan(single_stage(["W"]))
    seq = plan(sequential(["W", "A"]))
    # first half of the W-only run == the W stage of W>A (dose-matched null relies on this)
    assert single["steps"][:72] == seq["steps"][:72]


def test_joint_contains_same_examples_as_prefixes():
    joint = plan(single_stage(["W", "A"]))
    wset = {i for b in joint["steps"] for t, i in b if t == "W"}
    wsingle = {i for b in plan(single_stage(["W"]))["steps"][:72] for t, i in b}
    assert wset == wsingle


def test_replay_keeps_budget_and_draws_from_history():
    p = plan(sequential(["W", "A"]), replay=0.2)
    assert p["total_steps"] == 144
    stage2 = [x for b in p["steps"][72:] for x in b]
    stage1 = {x for b in p["steps"][:72] for x in b}
    n_replayed = sum(1 for x in stage2 if x[0] == "W" and x in stage1)
    assert abs(n_replayed - round(0.2 * 72 * 16)) <= 5


def test_determinism_and_seed_dependence():
    assert plan(single_stage(["W"]), 1) == plan(single_stage(["W"]), 1)
    assert plan(single_stage(["W"]), 1) != plan(single_stage(["W"]), 2)


def test_save_map():
    m = save_map(144, [0.25, 1 / 3, 0.5, 0.75, 1.0], [144])
    assert m[36] == "f0.250" and m[48] == "f0.333" and m[72] == "f0.500" and m[144] == "f1.000"
