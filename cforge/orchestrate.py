"""Notebook-friendly orchestration on top of modal_app. Everything is resume-safe:
finished work is detected from the Volume and skipped before any GPU container is started.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from cforge import grid as G


def upload_dir(vol, local_dir: str | Path, remote_dir: str) -> None:
    with vol.batch_upload(force=True) as b:
        b.put_directory(str(local_dir), remote_dir)


def upload_json(vol, obj, remote_path: str) -> None:
    import io

    with vol.batch_upload(force=True) as b:
        b.put_file(io.BytesIO(json.dumps(obj).encode()), remote_path)


def download_results(vol, local_dir: str | Path, remote_dir: str = "/results") -> list[str]:
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    got = []
    for e in vol.listdir(remote_dir, recursive=True):
        if str(e.type).endswith("FILE") or getattr(e.type, "name", "") == "FILE":
            dest = local_dir / Path(e.path).relative_to(remote_dir.strip("/"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                for chunk in vol.read_file(e.path):
                    f.write(chunk)
            got.append(str(dest))
    return got


def pending_trainings(specs: list[dict], status: dict) -> list[dict]:
    done = set(status["adapters"])
    return [s for s in specs if s["kind"] == "train" and s["run_id"] not in done]


def pending_merges(specs: list[dict], status: dict) -> list[dict]:
    done = set(status["merged"])
    return [s for s in specs if s["kind"] == "merge" and s["run_id"] not in done]


def pending_evals(specs: list[dict], status: dict) -> list[dict]:
    have = {tuple(x) for x in status["evaluated"]}
    out = []
    for s in specs:
        for ev in G.eval_specs_for(s):
            if (ev["run_id"], ev["ckpt"]) in have:
                continue
            if s["kind"] == "train" and s["run_id"] not in set(status["adapters"]):
                continue  # not trained yet
            if s["kind"] == "merge" and s["run_id"] not in set(status["merged"]):
                continue
            out.append(ev)
    return out


def batch_eval_specs(evs: list[dict], chunk: int = 12) -> list[list[dict]]:
    """Group adapter/base evals by model (<= chunk per container); every merged model gets its own call."""
    batches: list[list[dict]] = []
    by_model: dict[str, list[dict]] = {}
    for e in evs:
        if e["kind"] == "merged":
            batches.append([e])
        else:
            by_model.setdefault(e["model"], []).append(e)
    for lst in by_model.values():
        for i in range(0, len(lst), chunk):
            batches.append(lst[i:i + chunk])
    return batches

def _map(fn, items, log=print):
    """Parallel map that works inside Jupyter (no iteration of Function.map)."""
    calls = [fn.spawn(x) for x in items]
    out = []
    for c in calls:
        try:
            out.append(c.get())
        except Exception as e:  # keep going; report at the end
            log(f"  error: {e!r}")
            out.append(e)
    return out


# def _map(fn, items, log=print):
#     """Parallel map that works inside Jupyter (no iteration of Function.map)."""
#     calls = [fn.spawn(x) for x in items]
#     out = []
#     for c in calls:
#         try:
#             out.append(c.get())
#         except Exception as e:  # keep going; failures are logged, rerun the cell to retry them
#             log(f"  error: {e!r}")
#             out.append(e)
#     return out


def run_tier(funcs, specs: list[dict], status: dict, eval_chunk: int = 12, log=print) -> dict:
    """Train -> merge -> generate -> judge for a list of specs. `funcs` is the modal_app module."""
    tr = pending_trainings(specs, status)
    log(f"training {len(tr)} runs")
    _map(funcs.train_fn, tr, log)

    mg = pending_merges(specs, status)
    log(f"merging {len(mg)}")
    _map(funcs.merge_fn, mg, log)

    status = funcs.status_fn.remote()
    evs = pending_evals(specs, status)
    log(f"generating for {len(evs)} checkpoints")
    _map(funcs.eval_gen_fn, batch_eval_specs(evs, eval_chunk), log)

    status = funcs.status_fn.remote()
    unjudged = [k for k in status["evaluated"] if k not in status["judged"]]
    log(f"judging {len(unjudged)}")
    if unjudged:
        funcs.judge_fn.remote(unjudged)
    return funcs.status_fn.remote()

# def run_tier(funcs, specs: list[dict], status: dict, eval_chunk: int = 12, log=print) -> dict:
#     """Train -> merge -> generate -> judge for a list of specs. `funcs` is the modal_app module."""
#     tr = pending_trainings(specs, status)
#     log(f"training {len(tr)} runs")
#     for r in funcs.train_fn.map(tr, order_outputs=False, return_exceptions=True):
#         if isinstance(r, Exception):
#             log(f"  train error: {r!r}")
#     mg = pending_merges(specs, status)
#     log(f"merging {len(mg)}")
#     for r in funcs.merge_fn.map(mg, order_outputs=False, return_exceptions=True):
#         if isinstance(r, Exception):
#             log(f"  merge error: {r!r}")
#     status = funcs.status_fn.remote()
#     evs = pending_evals(specs, status)
#     log(f"generating for {len(evs)} checkpoints")
#     for r in funcs.eval_gen_fn.map(batch_eval_specs(evs, eval_chunk), order_outputs=False, return_exceptions=True):
#         if isinstance(r, Exception):
#             log(f"  eval error: {r!r}")
#     status = funcs.status_fn.remote()
#     unjudged = [k for k in status["evaluated"] if k not in status["judged"]]
#     log(f"judging {len(unjudged)}")
#     if unjudged:
#         funcs.judge_fn.remote(unjudged)
#     return funcs.status_fn.remote()
