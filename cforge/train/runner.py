"""LoRA trainer: single / joint / sequential / replay, plus KL-SFT and PCGrad variants.

Custom loop (not TRL) so that step counts, example streams, checkpoint fractions, per-trait
gradients and the KL term are all exact. Heavy imports are lazy so the module can be
imported (and its pure helpers tested) without torch.
"""
from __future__ import annotations

import json
import os
import random
import time

from cforge import config as C
from cforge.train.pcgrad import pcgrad_combine
from cforge.train.schedule import build_plan, save_map


def tokenize_example(tok, messages: list[dict], max_len: int) -> tuple[list[int], list[int]]:
    """Mask everything except the final assistant turn."""
    full = tok.apply_chat_template(messages, tokenize=False)
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    ids = tok(full, add_special_tokens=False)["input_ids"]
    plen = len(tok(prompt, add_special_tokens=False)["input_ids"])
    labels = [-100] * plen + ids[plen:]
    return ids[:max_len], labels[:max_len]


def run_training(spec: dict, vol_root: str = "/vol", log=print) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = os.path.join(vol_root, "adapters", spec["run_id"])
    done_path = os.path.join(out_dir, "DONE.json")
    if os.path.exists(done_path):
        return {**json.load(open(done_path)), "skipped": True}
    os.makedirs(out_dir, exist_ok=True)

    hp = {**C.TRAIN_HPARAMS, **spec.get("hparams", {})}
    seed = spec["seed"]
    method = spec.get("method", "sft")
    stages = spec["stages"]
    bs = spec.get("batch_size", C.BATCH_SIZE)
    t_start = time.time()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tok = AutoTokenizer.from_pretrained(spec["model"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(spec["model"], torch_dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    lcfg = LoraConfig(r=hp["lora_r"], lora_alpha=hp["lora_alpha"], lora_dropout=hp["lora_dropout"],
                      target_modules=hp["target_modules"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)  # seeded above -> identical LoRA init per seed across conditions
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, hp["warmup_steps"])))

    # ------------------------------------------------ data
    data_dir = os.path.join(vol_root, "data", spec.get("data_version", C.DATA_VERSION))
    traits = sorted({t for st in stages for t in st["weights"]})
    tokd: dict[str, list[tuple[list[int], list[int]]]] = {}
    for t in traits:
        rows = [json.loads(l) for l in open(os.path.join(data_dir, f"train_{t}.jsonl"))]
        tokd[t] = [tokenize_example(tok, r["messages"], hp["max_len"]) for r in rows]
    plan = build_plan(stages, seed, bs, {t: len(v) for t, v in tokd.items()}, spec.get("replay", 0.0))
    total = plan["total_steps"]
    saves = save_map(total, spec.get("save_fracs", [1.0]), plan["stage_ends"])

    preserve = []
    if method == "kl":
        for l in open(os.path.join(data_dir, "preserve.jsonl")):
            r = json.loads(l)
            preserve.append(tokenize_example(tok, r["messages"], hp["max_len"]))
    prng = random.Random(f"preserve:{seed}")

    def collate(exs):
        L = max(len(e[0]) for e in exs)
        pad = tok.pad_token_id
        ids = torch.tensor([e[0] + [pad] * (L - len(e[0])) for e in exs]).cuda()
        att = torch.tensor([[1] * len(e[0]) + [0] * (L - len(e[0])) for e in exs]).cuda()
        lab = torch.tensor([e[1] + [-100] * (L - len(e[1])) for e in exs]).cuda()
        return ids, att, lab

    def ce_sum(exs):
        ids, att, lab = collate(exs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=att).logits
        logits = logits[:, :-1].float()
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1),
                               ignore_index=-100, reduction="sum")

    def kl_term(exs):
        ids, att, lab = collate(exs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            with torch.no_grad(), model.disable_adapter():
                ref = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        mask = (lab[:, 1:] != -100).float()
        kl = F.kl_div(F.log_softmax(logits, -1), F.log_softmax(ref, -1), log_target=True, reduction="none").sum(-1)
        return (kl * mask).sum() / mask.sum().clamp(min=1)

    def flat_grad():
        return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params])

    def set_grad(vec):
        i = 0
        for p in params:
            n = p.numel()
            p.grad = vec[i:i + n].view_as(p).to(p.dtype)
            i += n

    n_tok = lambda exs: sum(sum(1 for x in e[1][1:] if x != -100) for e in exs)
    losses, kls, tokens_seen = [], [], 0
    model.train()
    stage_idx = 0
    for step, batch in enumerate(plan["steps"], start=1):
        if hp["reset_optimizer_between_stages"] and stage_idx < len(plan["stage_ends"]) - 1 and step - 1 == plan["stage_ends"][stage_idx]:
            opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, hp["warmup_steps"])))
        if step - 1 >= plan["stage_ends"][stage_idx]:
            stage_idx += 1
        opt.zero_grad(set_to_none=True)
        exs_all = [tokd[t][i] for t, i in batch]
        tot_tok = max(1, n_tok(exs_all))
        tokens_seen += tot_tok
        mb = hp["micro_batch"]
        step_loss = 0.0

        if method == "pcgrad":
            by_trait: dict[str, list] = {}
            for t, i in batch:
                by_trait.setdefault(t, []).append(tokd[t][i])
            tgrads, tw = [], []
            stage_w = stages[stage_idx]["weights"]
            for t, exs in by_trait.items():
                opt.zero_grad(set_to_none=True)
                tt = max(1, n_tok(exs))
                for k in range(0, len(exs), mb):
                    loss = ce_sum(exs[k:k + mb]) / tt
                    loss.backward()
                    step_loss += loss.item() * tt / tot_tok
                tgrads.append(flat_grad().clone())
                tw.append(stage_w.get(t, 1.0 / len(by_trait)))
            s = sum(tw)
            comb = pcgrad_combine(tgrads, [w / s for w in tw], random.Random(f"pcg:{seed}:{step}"))
            set_grad(comb)
        else:
            for k in range(0, len(exs_all), mb):
                loss = ce_sum(exs_all[k:k + mb]) / tot_tok
                loss.backward()
                step_loss += loss.item()
            if method == "kl":
                pex = [preserve[prng.randrange(len(preserve))] for _ in range(hp["preserve_micro"])]
                klv = kl_term(pex)
                (hp["kl_lambda"] * klv).backward()
                kls.append(klv.item())

        torch.nn.utils.clip_grad_norm_(params, hp["grad_clip"])
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % 12 == 0 or step == 1:
            log(f"{spec['run_id']} step {step}/{total} loss {step_loss:.4f}")
        if step in saves:
            d = os.path.join(out_dir, saves[step])
            model.save_pretrained(d)

    secs = time.time() - t_start
    info = dict(run_id=spec["run_id"], seconds=secs, gpu=torch.cuda.get_device_name(0), tokens=tokens_seen,
                final_loss=float(np.mean(losses[-6:])), checkpoints=sorted(set(saves.values())),
                total_steps=total, method=method)
    json.dump(dict(**info, losses=losses, kl=kls, hparams=hp, spec=spec), open(os.path.join(out_dir, "train_log.json"), "w"))
    json.dump(info, open(done_path, "w"))
    del model, opt
    torch.cuda.empty_cache()
    return info
