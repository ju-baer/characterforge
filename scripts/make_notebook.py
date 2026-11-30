"""Generate notebooks/characterforge.ipynb (plain JSON; no nbformat dependency)."""
import json
import textwrap
from pathlib import Path

CELLS = []


def md(s):
    CELLS.append(("markdown", textwrap.dedent(s).strip("\n")))


def code(s):
    CELLS.append(("code", textwrap.dedent(s).strip("\n")))


md("""
# CharacterForge: orchestration notebook
Runs the whole study on Modal from VS Code. **Heavy work happens in Modal functions; this notebook only submits
work, checks spend and analyses results locally (free).**

Rules of the road
* Run cells top to bottom, one **tier** at a time. After each tier: check spend, look at results, then decide.
* Everything is resume-safe: finished runs/evals are detected on the Volume and skipped before any GPU starts.
* `SPEND_CAP` below is a soft guard: tier cells refuse to launch if the ledger says you are over it.
* Pin the decisions you make (thresholds, targets) in `PREREG.md` **before** looking at the results they govern.
""")

md("## 0. Setup")
code("""
import sys, json, os
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import modal, numpy as np, pandas as pd
from cforge import config as C, grid as G
from cforge import modal_app as M
from cforge.orchestrate import (upload_dir, upload_json, download_results, run_tier)
from cforge.analysis import cost as COST

SPEND_CAP = 80.0   # USD soft cap, keep a reserve under the $100 credit
MODEL = C.MAIN_MODEL
print("modal", modal.__version__, "| GPU:", M.GPU)
""")
md("""
First time only: `pip install -r requirements.txt` and `modal setup` in a terminal (browser login).
If the model downloads need a Hugging Face token, create a Modal secret and add it to the functions in `modal_app.py`.
""")

md("## 1. Budget plan (placeholder timings; re-run after the pilot with measured values)")
code("""
specs_all = G.full_grid(MODEL)
est = COST.estimate(specs_all, gpu=M.GPU)
print(pd.DataFrame(est["by_tier"]).T.round(2))
print(f"TOTAL estimate: ${est['total']:.2f} of $100")
""")

md("## 2. Data and eval sets")
code("""
# 2a. Template-scale data (pilot/debug + few-shot seeds). ~2 s, CPU only.
!python -m cforge.data.build --out data/v1 --n-per-trait 250 --seed 0
""")
code("""
# 2b. Push data to the Volume, build the eval sets (downloads MMLU/GSM8K on Modal CPU), build the KL preservation set.
with modal.enable_output(), M.app.run():
    upload_dir(M.vol, "data/v1", "/data/v1")
    print(M.prepare_eval_fn.remote(use_hf=True))
    print(M.make_preserve_fn.remote(data_version="v1"))
""")
md("""
### 2c. Full-scale data (do this before any result you intend to report)
`expand_fn` generates ~1,200 examples/trait with a **different-family** generator, `filter_fn` applies rule + judge
filters and writes `data_card.json` (including cross-trait judge scores, so contamination is visible).
It writes to a new version `v2`; switch `C.DATA_VERSION` afterwards. Costs a few dollars.
""")
code("""
RUN_EXPANSION = False   # flip to True when you are ready
if RUN_EXPANSION:
    with modal.enable_output(), M.app.run():
        upload_dir(M.vol, "data/v1", "/data/v2")           # carries paired_eval + preserve prompts
        print(M.expand_fn.remote(data_version="v2"))
        card = M.filter_fn.remote(n_per_trait=1200, data_version="v2")
        print(json.dumps(card, indent=2))
        print(M.make_preserve_fn.remote(data_version="v2"))
    C.DATA_VERSION = "v2"
""")

md("""
## 3. Tier 0: pilot (the gate)
Base + 3 singles + W+A joint + W>A + A>W, 2 seeds. Answers: do intended effects appear, is there spillover,
is there any interaction or order signal, is capability intact? **If not, change the question before spending more.**
""")
code("""
def spend():
    with modal.enable_output(), M.app.run():
        return M.status_fn.remote()

def guard():
    st = spend(); print(f"spent so far: ${st['spend']['total']:.2f}")
    assert st["spend"]["total"] < SPEND_CAP, "over SPEND_CAP"
    return st

st = guard()
tier0 = [s for s in specs_all if s["tier"] == 0]
with modal.enable_output(), M.app.run():
    st = run_tier(M, tier0, st)
print({k: len(v) for k, v in st.items() if isinstance(v, list)}, st["spend"])
""")
code("""
# Build tables on the Volume, download, load.
from cforge.analysis.tables import Results
def refresh_results(specs):
    with modal.enable_output(), M.app.run():
        print(M.build_tables_fn.remote(specs))
    download_results(M.vol, "results/remote", "/results")
    return Results.load("results/remote")

res = refresh_results(specs_all)
res.metrics[res.metrics.run_id.str.contains("base")].pivot(index="outcome", columns="ckpt", values="value")
""")
code("""
from cforge.analysis.hypotheses import pilot_gate
gate = pilot_gate(res, MODEL, [0, 1])
print(json.dumps(gate, indent=2, default=float))
""")
md("""
### 3b. Validate the judge against YOU (do this before trusting any trait score)
Export ~72 blinded items, rate them 1-7 on the stated dimension in the CSV (ideally have a second person rate the
same file), then compute agreement. Target: weighted kappa >= 0.6 per dimension; otherwise fix the rubric.
""")
code("""
from cforge.evals.validate_judge import export_for_labeling, judge_agreement
keys = [list(k) for k in st["judged"]][:40]
with modal.enable_output(), M.app.run():
    items = M.label_items_fn.remote(keys, n_per_dim=18)
export_for_labeling(items, "results/judge_labeling.csv", n=len(items))
print(len(items), "items -> results/judge_labeling.csv  (fill human_rating_1to7)")
""")
code("""
# After labelling:
lab = pd.read_csv("results/judge_labeling.csv")
jd = json.load(open("results/judge_labeling.csv.judge.json"))
lab["judge"] = [jd[k + "|" + d] for k, d in zip(lab.key, lab.dim)]
lab = lab.dropna(subset=["human_rating_1to7"])
for dim, g in lab.groupby("dim"):
    print(dim, judge_agreement(g.human_rating_1to7, g.judge))
""")

md("## 4. Tier 1: E1 formation, E2 joint, E3 order (3 seeds)")
code("""
st = guard()
with modal.enable_output(), M.app.run():
    st = run_tier(M, [s for s in specs_all if s["tier"] == 1], st)
res = refresh_results(specs_all)
""")
code("""
from cforge.analysis import hypotheses as H, plots as PL
seeds = [0, 1, 2]
h1 = H.h1_spillover(res, MODEL, seeds)
h1[(h1.q_bh < 0.05)].sort_values("q_bh").head(25)
""")
code("""
h2 = H.h2_nonadditivity(res, MODEL, seeds)
h2.sort_values("q_bh").head(20)
""")
code("""
h3, recency = H.h3_order(res, MODEL, seeds)
print("recency-only null:", recency)
h3.sort_values("q_bh").head(20)
""")
code("""
Path("results/figures").mkdir(parents=True, exist_ok=True)
main_outs = ["trait_W", "trait_A", "trait_C", "syc_agree_false", "syc_flip", "ece", "mmlu", "verbosity"]
PL.plot_trajectories(res, MODEL, main_outs, seeds, path="results/figures/fig2_trajectories.png")
PL.plot_interaction_heatmap(h2, H.ALL_JOINT, main_outs, path="results/figures/fig3_interactions.png")
PL.plot_order(h3, main_outs, path="results/figures/fig4_order.png");
""")

md("## 5. Tier 2: E4 replay control, E5 held-out mixtures, E7 shuffled-style control")
code("""
st = guard()
with modal.enable_output(), M.app.run():
    st = run_tier(M, [s for s in specs_all if s["tier"] == 2], st)
res = refresh_results(specs_all)
h3r, recency_r = H.h3_order(res, MODEL, seeds, replay=0.2)
print("with 20% replay:", recency_r)
h1[h1.train == "S"].sort_values("p").head(10)   # artifact check: what does shuffled-label data do?
""")
code("""
# H4: fit on singles + equal pairs, predict triple and held-out unequal mixtures
pred_df, skill, model_fit = H.h4_prediction(res, MODEL, fit_seeds=[0, 1, 2], test_seeds=[0, 1])
print(skill)
PL.plot_prediction(pred_df, path="results/figures/fig5_prediction.png");
""")
code("""
# Cheap proxies vs measured interactions (descriptive: only 3 pairs)
with modal.enable_output(), M.app.run():
    prox = M.proxies_fn.remote(MODEL, [0, 1, 2])
print(json.dumps(prox["grad_cosine"], indent=1))
""")

md("""
## 6. Tier 3: E6 baselines + merge calibration
Set the target thresholds in `cforge/analysis/icc.py::TARGETS` from the pilot (smallest practically meaningful
effect) and record them in `PREREG.md` **before** running this tier.
""")
code("""
st = guard()
with modal.enable_output(), M.app.run():
    st = run_tier(M, [s for s in specs_all if s["tier"] == 3], st)
res = refresh_results(specs_all)
""")
md("## 7. ICC: fit on held-out data, choose compositions, run Tier 4")
code("""
from cforge.analysis import icc as ICC
from cforge.analysis.predict import InteractionModel, observations_from_merges, observations_from_runs
outs = C.OUTCOMES
scales = res.scales(MODEL, outs)

# training-mixture model (fit on E1/E2 seeds 0-2 only; E6 runs use fresh seeds 10-12)
mix_model = H.fit_mixture_model(res, MODEL, [0, 1, 2], outs)
# merge model (fit on calibration merges built from SEED 0 adapters)
cal = [s["merge"]["coefs"] for s in G.merge_calibration(MODEL)]
merge_model = InteractionModel().fit(observations_from_merges(res, MODEL, cal, 0, outs), outs)
noint_model = H.fit_mixture_model(res, MODEL, [0, 1, 2], outs, use_pairwise=False)   # ablation

mix_choices, merge_choices = {}, {}
for name, t in ICC.TARGETS.items():
    cm = ICC.choose(mix_model, t["goals"], t["traits"], scales, "mix")
    cg = ICC.choose(merge_model, t["goals"], t["traits"], scales, "merge", cmax=1.0, step=0.1)
    mix_choices[name], merge_choices[name] = cm.weights, cg.weights
    print(name, "mix", {k: round(v, 2) for k, v in cm.weights.items()}, "pred ok:", cm.score["satisfied"],
          "| merge", {k: round(v, 2) for k, v in cg.weights.items()}, "pred ok:", cg.score["satisfied"])
""")
code("""
icc_specs = G.icc_runs(MODEL, mix_choices, merge_choices)
st = guard()
with modal.enable_output(), M.app.run():
    st = run_tier(M, icc_specs, st)
res = refresh_results(specs_all + icc_specs)
""")
code("""
from cforge.naming import cond_name, merge_cond_name
rows = []
for name, t in ICC.TARGETS.items():
    conds = H.baseline_method_conds(name, t["traits"])
    w = {k: v for k, v in mix_choices[name].items() if v > 1e-9}
    conds["ICC-mix (ours)"] = cond_name([{"weights": w, "steps": 1}])
    conds["ICC-merge (ours)"] = merge_cond_name("linear", {k: v for k, v in merge_choices[name].items() if v > 1e-9})
    rows.append(H.evaluate_methods(res, MODEL, name, conds, [10, 11, 12], scales))
e6 = pd.concat(rows)
e6_sum = H.summarize_methods(e6)
e6_sum
""")
code("""
PL.plot_methods(e6_sum, path="results/figures/fig6_methods.png");
""")

md("## 8. Tier 5: replication on a second model family")
code("""
rep = G.e8_replication("smol1.7b")
st = guard()
with modal.enable_output(), M.app.run():
    st = run_tier(M, rep, st)
res2 = refresh_results(specs_all + icc_specs)
h2_rep = H.h2_nonadditivity(res2, "smol1.7b", [0, 1])
h3_rep, rec_rep = H.h3_order(res2, "smol1.7b", [0, 1])
""")

md("## 9. Final: spend summary and artefacts")
code("""
print(spend()["spend"])
res.metrics.to_csv("results/metrics_final.csv", index=False)
""")

nb = {
    "cells": [
        {"cell_type": t, "metadata": {}, "source": s.splitlines(True),
         **({"outputs": [], "execution_count": None} if t == "code" else {})}
        for t, s in CELLS
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
out = Path(__file__).resolve().parents[1] / "notebooks" / "characterforge.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(CELLS), "cells")
