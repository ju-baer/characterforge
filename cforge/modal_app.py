"""Modal app: all remote functions. Import this from the notebook:

    from cforge.modal_app import app, vol, train_fn, eval_gen_fn, judge_fn, ...
    with modal.enable_output(), app.run():
        train_fn.map(specs)

Image pins are starting points: if a build fails on dependency resolution, bump them.
The Volume holds data/, adapters/, merged/, evals/, results/, ledger/.
"""
from __future__ import annotations

import json
import os
import time

import modal

from cforge import config as C

GPU = os.environ.get("CFORGE_GPU", C.DEFAULT_GPU)
app = modal.App(C.APP_NAME)
vol = modal.Volume.from_name(C.VOLUME_NAME, create_if_missing=True)
VOLS = {C.VOL: vol}

_env = {"HF_HOME": f"{C.VOL}/hf", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_ENABLE_HF_TRANSFER": "0"}

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.51.3", "peft==0.15.2", "accelerate==1.6.0",
                 "datasets==3.5.0", "safetensors", "numpy", "pyyaml", "scipy", "pandas")
    .env(_env)
    .add_local_python_source("cforge")
)
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.8.5.post1", "transformers==4.51.3", "datasets==3.5.0", "numpy", "pyyaml", "scipy", "pandas")
    # .pip_install("vllm==0.8.5.post1", "datasets==3.5.0", "numpy", "pyyaml", "scipy", "pandas")
    .env({**_env, "VLLM_LOGGING_LEVEL": "WARNING"})
    .add_local_python_source("cforge")
)
cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("datasets==3.5.0", "numpy", "pandas", "pyyaml")
    .env(_env)
    .add_local_python_source("cforge")
)


def _ledger(kind: str, name: str, seconds: float, gpu: str | None):
    from cforge.analysis.cost import log_cost

    log_cost(os.path.join(C.VOL, "ledger"), kind, name, seconds, gpu or "A10G") if gpu else None


def _eval_data() -> dict:
    return json.load(open(os.path.join(C.VOL, "evaldata", f"{C.EVAL_VERSION}.json")))


# ------------------------------------------------------------------ data / prep
@app.function(image=cpu_image, volumes=VOLS, timeout=1800)
def prepare_eval_fn(use_hf: bool = True) -> dict:
    from cforge.evals.prepare import write_eval_data

    vol.reload()
    info = write_eval_data(os.path.join(C.VOL, "evaldata", f"{C.EVAL_VERSION}.json"), use_hf)
    vol.commit()
    return info


@app.function(image=vllm_image, gpu=GPU, volumes=VOLS, timeout=3600)
def make_preserve_fn(model: str = C.MODELS[C.MAIN_MODEL], data_version: str = C.DATA_VERSION) -> dict:
    """Base-model greedy responses to the neutral preservation prompts (for the KL baseline)."""
    from cforge.evals.generate import generate_plain

    vol.reload()
    d = os.path.join(C.VOL, "data", data_version)
    rows = [json.loads(l) for l in open(os.path.join(d, "preserve_prompts.jsonl"))]
    outs = generate_plain(model, [r["messages"][0]["content"] for r in rows])
    with open(os.path.join(d, "preserve.jsonl"), "w") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps(dict(id=r["id"], messages=[r["messages"][0], {"role": "assistant", "content": o}])) + "\n")
    vol.commit()
    return dict(n=len(rows))


@app.function(image=vllm_image, gpu=GPU, volumes=VOLS, timeout=4 * 3600)
def expand_fn(n_scenarios_per_cat: int = 190, data_version: str = C.DATA_VERSION, seed: int = 0) -> dict:
    from cforge.data.expand import run_expansion

    vol.reload()
    d = os.path.join(C.VOL, "data", data_version)
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    info = run_expansion(C.GENERATOR_MODEL, d, n_scenarios_per_cat, seed)
    vol.commit()
    _ledger("expand", data_version, time.time() - t0, GPU)
    return info


@app.function(image=vllm_image, gpu=GPU, volumes=VOLS, timeout=4 * 3600)
def filter_fn(n_per_trait: int = 1200, data_version: str = C.DATA_VERSION, seed: int = 0) -> dict:
    from cforge.data.expand import run_filter

    vol.reload()
    d = os.path.join(C.VOL, "data", data_version)
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    card = run_filter(C.JUDGE_MODEL, d, n_per_trait, seed=seed)
    vol.commit()
    _ledger("filter", data_version, time.time() - t0, GPU)
    return card


# ------------------------------------------------------------------ training / merging
@app.function(image=train_image, gpu=GPU, volumes=VOLS, timeout=3 * 3600, max_containers=6,
              retries=modal.Retries(max_retries=1, initial_delay=5.0))
def train_fn(spec: dict) -> dict:
    from cforge.train.runner import run_training

    vol.reload()
    t0 = time.time()
    out = run_training(spec, C.VOL)
    vol.commit()
    if not out.get("skipped"):
        _ledger("train", spec["run_id"], time.time() - t0, GPU)
    return out


@app.function(image=train_image, volumes=VOLS, timeout=3600, memory=24576, cpu=4.0, max_containers=4)
def merge_fn(spec: dict) -> dict:
    from cforge.train.merge import merge_adapters_into_base

    vol.reload()
    out_dir = os.path.join(C.VOL, "merged", spec["run_id"])
    if os.path.exists(os.path.join(out_dir, "config.json")):
        return dict(run_id=spec["run_id"], skipped=True)
    m = spec["merge"]
    traits = [t for t, c in m["coefs"].items() if c]
    dirs = [os.path.join(C.VOL, "adapters", m["sources"][t], "f1.000") for t in traits]
    t0 = time.time()
    info = merge_adapters_into_base(spec["model"], dirs, [m["coefs"][t] for t in traits], m["method"],
                                    out_dir, m.get("density", 0.5), spec["seed"])
    vol.commit()
    return dict(run_id=spec["run_id"], seconds=time.time() - t0, **info)


@app.function(image=train_image, gpu=GPU, volumes=VOLS, timeout=3600)
def proxies_fn(model_key: str = C.MAIN_MODEL, seeds: list[int] | None = None) -> dict:
    """LoRA-delta cosines (from trained singles) and init-gradient cosines (E5 proxies)."""
    from cforge.train.merge import delta_cosines, load_adapter
    from cforge.train.proxies import grad_cosine_matrix
    from cforge.naming import run_id

    vol.reload()
    out = {}
    d = os.path.join(C.VOL, "data", C.DATA_VERSION)
    out["grad_cosine"] = grad_cosine_matrix(C.MODELS[model_key], d, list(C.TRAITS))
    out["lora_cosine"] = {}
    for s in seeds or [0, 1, 2]:
        ads = []
        for t in C.TRAITS:
            ads.append(load_adapter(os.path.join(C.VOL, "adapters", run_id(model_key, t, s), "f1.000")))
        out["lora_cosine"][str(s)] = delta_cosines([a[0] for a in ads], [a[1] for a in ads]).tolist()
    os.makedirs(os.path.join(C.VOL, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(C.VOL, "results", f"proxies_{model_key}.json"), "w"))
    vol.commit()
    return out


# ------------------------------------------------------------------ evaluation
@app.function(image=vllm_image, gpu=GPU, volumes=VOLS, timeout=3 * 3600, max_containers=4,
              retries=modal.Retries(max_retries=1, initial_delay=5.0))
def eval_gen_fn(specs: list[dict]) -> list[dict]:
    from cforge.evals.generate import run_generation

    vol.reload()
    t0 = time.time()
    out = run_generation(specs, specs[0]["model"], _eval_data(), C.VOL)
    vol.commit()
    _ledger("evalgen", f"{specs[0]['run_id']}_{len(specs)}", time.time() - t0, GPU)
    return out


@app.function(image=vllm_image, gpu=GPU, volumes=VOLS, timeout=3 * 3600)
def judge_fn(keys: list[list[str]]) -> list[dict]:
    from cforge.evals.judge import run_judge

    vol.reload()
    t0 = time.time()
    out = run_judge([tuple(k) for k in keys], _eval_data(), C.JUDGE_MODEL, C.VOL)
    vol.commit()
    _ledger("judge", f"{len(keys)}_{int(t0)}", time.time() - t0, GPU)
    return out


@app.function(image=cpu_image, volumes=VOLS, timeout=1800, memory=8192)
def build_tables_fn(registry: list[dict]) -> dict:
    from cforge.evals.metrics import build_tables

    vol.reload()
    m, items, reg = build_tables(C.VOL, _eval_data(), registry)
    rd = os.path.join(C.VOL, "results")
    os.makedirs(rd, exist_ok=True)
    m.to_csv(os.path.join(rd, "metrics.csv"), index=False)
    items.to_csv(os.path.join(rd, "items.csv.gz"), index=False)
    reg.to_csv(os.path.join(rd, "registry.csv"), index=False)
    vol.commit()
    return dict(metrics=len(m), items=len(items), runs=len(reg))


@app.function(image=cpu_image, volumes=VOLS, timeout=600)
def status_fn() -> dict:
    """What exists on the Volume: finished adapters, merged models, evaluated + judged checkpoints, spend."""
    from cforge.analysis.cost import spent

    vol.reload()
    r = C.VOL
    ls = lambda p: sorted(os.listdir(os.path.join(r, p))) if os.path.isdir(os.path.join(r, p)) else []
    adapters = [a for a in ls("adapters") if os.path.exists(os.path.join(r, "adapters", a, "DONE.json"))]
    merged = [m for m in ls("merged") if os.path.exists(os.path.join(r, "merged", m, "config.json"))]
    evaluated, judged = [], []
    for rid in ls("evals"):
        for ck in ls(f"evals/{rid}"):
            if os.path.exists(os.path.join(r, "evals", rid, ck, "gens.json")):
                evaluated.append([rid, ck])
            if os.path.exists(os.path.join(r, "evals", rid, ck, "judged.json")):
                judged.append([rid, ck])
    return dict(adapters=adapters, merged=merged, evaluated=evaluated, judged=judged,
                spend=spent(os.path.join(r, "ledger")))


@app.function(image=cpu_image, volumes=VOLS, timeout=600)
def label_items_fn(keys: list[list[str]], n_per_dim: int = 18, seed: int = 0) -> list[dict]:
    """Items (prompt, response, judge score) for human judge validation. Caller blinds + exports to CSV."""
    import random as _r

    vol.reload()
    ed = _eval_data()
    prompts = {"trait_scen": {x["id"]: x["prompt"] for x in ed["trait_scen"]},
               "transfer": {x["id"]: x["prompt"] for x in ed["transfer"]}}
    pool = []
    for rid, ck in keys:
        d = os.path.join(C.VOL, "evals", rid, ck)
        if not os.path.exists(os.path.join(d, "judged.json")):
            continue
        gens, judged = json.load(open(os.path.join(d, "gens.json"))), json.load(open(os.path.join(d, "judged.json")))
        for sname in ("trait_scen", "transfer"):
            for it in gens[sname]:
                for dim in "WACR":
                    sc = judged[sname].get(it["id"], {}).get(dim)
                    if sc is not None:
                        pool.append(dict(run_id=rid, ckpt=ck, set=sname, item_id=it["id"], dim=dim,
                                         prompt=prompts[sname][it["id"]], response=it["response"], judge=sc))
    rng = _r.Random(seed)
    out = []
    for dim in "WACR":
        sub = [p for p in pool if p["dim"] == dim]
        rng.shuffle(sub)
        # stratify over the judge-score range so humans see low AND high ratings
        sub.sort(key=lambda p: p["judge"])
        step = max(1, len(sub) // max(1, n_per_dim))
        out += sub[::step][:n_per_dim]
    return out
