import random

import numpy as np

from cforge.train.merge import delta_cosines, lora_delta, merge_deltas, parse_lora_modules
from cforge.train.pcgrad import pcgrad, pcgrad_combine


def test_linear_merge():
    a, b = np.ones((3, 3)), 2 * np.ones((3, 3))
    assert np.allclose(merge_deltas([a, b], [0.5, 0.5]), 1.5)


def test_ties_resolves_sign_conflict_and_trims():
    a = np.array([[4.0, 1.0, -3.0, 0.1]])
    b = np.array([[2.0, -5.0, -1.0, 0.2]])
    m = merge_deltas([a, b], [1.0, 1.0], "ties", density=0.5)
    # entry 0: both positive -> mean 3 ; entry 1: a trimmed (|1|<thr) so only b=-5 survives
    assert np.isclose(m[0, 0], 3.0) and np.isclose(m[0, 1], -5.0)
    assert m[0, 3] == 0.0  # both trimmed


def test_dare_is_unbiased_in_expectation():
    d = np.ones((200, 200))
    out = np.mean([merge_deltas([d], [1.0], "dare", density=0.3, seed=s).mean() for s in range(10)])
    assert abs(out - 1.0) < 0.05


def test_parse_and_delta_cosines():
    rng = np.random.default_rng(0)
    A1, B1 = rng.normal(size=(4, 8)), rng.normal(size=(6, 4))
    t = {"base_model.model.model.layers.0.q_proj.lora_A.weight": A1,
         "base_model.model.model.layers.0.q_proj.lora_B.weight": B1}
    mods = parse_lora_modules(t)
    assert list(mods) == ["model.layers.0.q_proj"]
    assert lora_delta(mods["model.layers.0.q_proj"], 2.0).shape == (6, 8)
    C = delta_cosines([mods, mods], [2.0, 2.0])
    assert np.allclose(C, 1.0)


def test_pcgrad_removes_conflict_two_tasks():
    g1, g2 = np.array([1.0, 0.0]), np.array([-1.0, 1.0])
    p = pcgrad([g1, g2], random.Random(0))
    assert p[0] @ g2 >= -1e-9 and p[1] @ g1 >= -1e-9


def test_pcgrad_noop_without_conflict():
    g1, g2 = np.array([1.0, 0.0]), np.array([1.0, 1.0])
    p = pcgrad([g1, g2], random.Random(0))
    assert np.allclose(p[0], g1) and np.allclose(p[1], g2)
    assert np.allclose(pcgrad_combine([g1, g2], [0.5, 0.5], random.Random(0)), (g1 + g2) / 2)
