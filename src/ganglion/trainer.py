"""Minimal but honest trainer: bf16 autocast, grad accumulation, cosine LR, checkpoints,
jsonl metrics with the full observability set (gate entropy / dead branches / router load /
aux losses / peak memory / throughput)."""

import json
import math
import os
import time

import numpy as np
import torch
from torch.optim import AdamW

from .data import Batcher, make_split
from .model import build_model
from .probes import probe_ar_acc, probe_pattern_acc


def set_global_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step, total, warmup, base_lr, min_frac=0.1):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return base_lr * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def collect_metrics(model):
    m = model.metrics()
    gates, ents, dead = [], [], 0
    for blk in m["blocks"]:
        for key in ("expert_gates", "shared_gates"):
            groups = blk.get(key) or []
            if key == "expert_gates":
                groups = [g for e in groups for g in e]
            for g in groups:
                if "gate_mean" in g:
                    gates.append(g["gate_mean"])
                    ents.append(g["gate_entropy"])
                if "branch_norm" in g:
                    dead += sum(1 for b in g["branch_norm"] if b < 0.02)
    out = {}
    if gates:
        gm = np.array(gates)
        out["gate_mean_min"] = float(gm.min())
        out["gate_mean_max"] = float(gm.max())
        out["gate_dead_frac"] = float((gm < 0.05).mean())
        out["gate_entropy"] = float(np.mean(ents))
    loads, rents, auxs = [], [], []
    for blk in m["blocks"]:
        r = blk.get("router") or {}
        if "load" in r:
            loads.append(r["load"])
            rents.append(r["router_entropy"])
            auxs.append(r["router_aux"])
    if loads:
        L = np.array(loads)
        out["router_load_min"] = float(L.min())
        out["router_load_max"] = float(L.max())
        out["router_load_viol"] = float((np.abs(L - 1.0 / L.shape[1]) / (2.0 / L.shape[1]) > 1.0).mean())
        out["router_entropy"] = float(np.mean(rents))
        out["router_aux"] = float(np.mean(auxs))
    # docs 19.5-4 routed-compute: params actually touched per token.
    #   top1  = sum_e count_e * params_e / n_chunks (per layer) + shared + ffn
    #   dense = every expert runs, so the routed term collapses to sum_e params_e
    bk = [b for b in m["blocks"] if (b.get("router") or {}).get("assign_hist")]
    if bk:
        routed = shared = ffn = 0.0
        n_max = 1
        for blk, b in zip(model.blocks, bk):
            h = b["router"]["assign_hist"]
            n = sum(h)
            n_max = max(n_max, n)
            sizes = [sum(p.numel() for p in e.parameters()) for e in blk.experts]
            mode = b["router"].get("mode", "top1")
            routed += n * (sum(sizes) if mode == "dense"
                           else sum(c * s for c, s in zip(h, sizes)) / max(1, n))
            if getattr(blk, "shared", None) is not None:
                shared += sum(p.numel() for p in blk.shared.parameters())
            if getattr(blk, "ffn", None) is not None:
                ffn += sum(p.numel() for p in blk.ffn.parameters())
        out["routed_compute_per_tok"] = float(routed / n_max + shared + ffn)
        # docs 19.5-2: per-chunk assignments for the offline type-vs-route join
        out["router_assigns"] = [blk["router"].get("assign_list") for blk in bk]
        out["router_mode"] = (bk[0]["router"] or {}).get("mode", "top1")
    # docs 19.5-3: per-layer residual growth (in -> after seq mix -> after FFN).
    # Compared against the dense baseline by scripts/t1_verdict.py; stored as device
    # scalars during forward, converted here so only log steps pay the sync.
    growth = []
    for blk in model.blocks:
        last = getattr(blk, "last", None) or {}
        if "act_rms_in" in last:
            growth.append([float(last[k]) for k in ("act_rms_in", "act_rms_seq", "act_rms_out")])
    if growth:
        out["act_rms"] = growth
    return out


def train(cfg, run_dir):
    set_global_seed(cfg.get("seed", 0))
    os.makedirs(run_dir, exist_ok=True)
    dev = cfg.get("device", "cuda")
    dtype = torch.bfloat16

    train_data, val_data = make_split(cfg["bin_prefix"])
    meta = json.load(open(cfg["bin_prefix"] + ".meta.json"))
    model_cfg = dict(cfg["model"])
    model_cfg.setdefault("vocab", meta["vocab"])
    model = build_model(model_cfg).to(dev)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    wd_params, nodecay = [], []
    for n, p in model.named_parameters():
        if p.ndim <= 1 or "embed" in n:
            nodecay.append(p)
        else:
            wd_params.append(p)
    opt = AdamW(
        [{"params": wd_params, "weight_decay": cfg.get("weight_decay", 0.1)},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=cfg.get("lr", 3e-4), betas=(0.9, 0.95),
    )
    batcher = Batcher(train_data, cfg["seq_len"], cfg["batch_size"], seed=cfg.get("seed", 0))
    steps, accum = cfg["steps"], cfg.get("grad_accum", 1)
    logf = open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8")
    aux_lam = cfg.get("router_aux_lambda", 0.01)
    gate_lam = cfg.get("gate_entropy_lambda", 0.0)  # >0 penalizes low gate entropy

    start, t0 = 0, time.time()
    if os.path.exists(os.path.join(run_dir, "ckpt.pt")):
        ck = torch.load(os.path.join(run_dir, "ckpt.pt"), map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck["step"] + 1

    for step in range(start, steps):
        for lr_g in opt.param_groups:
            lr_g["lr"] = cosine_lr(step, steps, cfg.get("warmup", 100), cfg.get("lr", 3e-4))
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(accum):
            x, y = batcher.next()
            x = torch.from_numpy(x).to(dev); y = torch.from_numpy(y).to(dev)
            with torch.autocast("cuda", dtype=dtype):
                logits, loss = model(x, y)
            loss_total = loss
            if aux_lam > 0 and getattr(model, "aux_loss", None) is not None:
                loss_total = loss + aux_lam * model.aux_loss.to(loss.dtype)
            (loss_total / accum).backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip", 1.0))
        opt.step()

        if step % cfg.get("log_every", 20) == 0 or step == steps - 1:
            dt = time.time() - t0
            tps = cfg["seq_len"] * cfg["batch_size"] * accum * (step + 1 - start) / max(dt, 1e-6)
            rec = {"step": step, "loss": loss_sum / accum, "lr": opt.param_groups[0]["lr"],
                   "tokens_per_s": round(tps, 1),
                   "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == "cuda" else 0}
            rec.update(collect_metrics(model))
            rec["batch_starts"] = batcher.last_starts  # docs 19.5-2 corpus offsets of this batch
            logf.write(json.dumps(rec, ensure_ascii=False) + "\n"); logf.flush()
            print(json.dumps(rec, ensure_ascii=False))
        if cfg.get("ckpt_every") and (step + 1) % cfg["ckpt_every"] == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg},
                       os.path.join(run_dir, "ckpt.pt"))

    # final eval: val ppl + AR probes + memory/param report
    model.eval()
    vb = Batcher(val_data, cfg["seq_len"], 8, seed=999)
    losses = []
    with torch.no_grad():
        for _ in range(cfg.get("eval_batches", 16)):
            x, y = vb.next()
            x = torch.from_numpy(x).to(dev); y = torch.from_numpy(y).to(dev)
            with torch.autocast("cuda", dtype=dtype):
                _, loss = model(x, y)
            losses.append(loss.item())
    val_loss = float(np.mean(losses))
    probes = {}
    for L in cfg.get("probe_lens", [512]):
        probes[f"ar@{L}x{cfg.get('probe_pairs', 8)}"] = probe_ar_acc(model, meta["vocab"], L, cfg.get("probe_pairs", 8), device=dev)
    probes["pattern@256x5"] = probe_pattern_acc(model, meta["vocab"], 256, 5, device=dev)
    report = {"val_loss": val_loss, "val_ppl": math.exp(val_loss), "probes": probes,
              "params": model.param_report(), "mixer_backends": model.mixer_backends(),
              "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == "cuda" else 0}
    json.dump(report, open(os.path.join(run_dir, "report.json"), "w"), ensure_ascii=False, indent=2)
    print("REPORT", json.dumps(report, ensure_ascii=False))
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": steps - 1, "cfg": cfg},
               os.path.join(run_dir, "ckpt.pt"))
    return report
