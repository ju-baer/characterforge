from cforge import config as C
from cforge.analysis.hypotheses import pilot_gate
from tests.synth import make_results


def test_pilot_gate_runs_on_synthetic_world(monkeypatch):
    # synthetic world uses outcomes o1/o2; map the trait outcomes so the gate has data to read
    res = make_results([0, 1], noise=0.0)
    monkeypatch.setattr(C, "OUTCOMES", ["o1", "o2"])
    monkeypatch.setattr(C, "OFFTARGET_PRIMARY", ["o2"])
    g = pilot_gate(res, "m", [0, 1])
    assert set(g["verdict"]) == {"intended_effects_reliable", "spillover_visible", "interaction_visible",
                                 "order_visible", "capability_ok"}
    assert g["interaction_WA_max_sd"] > 0
