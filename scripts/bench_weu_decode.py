"""WEU decode bench (doc 10.14): autoregressive L=1, membrane held across steps.

Scenario 5.4: prompt prefill + single-token steps with KV cache and persistent
WEU membrane. dim384 family (doc 10.15, FFN-emission coverage):
  d384_dense  : w_a_dense  (mixer weu dense + SwiGLU FFN)      -- baseline
  d384_mix50  : w_g_noexp  (mixer fire rho*=0.5 + SwiGLU)
  d384_ffn50  : f_f1       (mixer dense + FFN fire rho*=0.5)   -- coverage lever
  d384_dual50 : f_f2       (mixer fire + FFN fire, dual emission)
  d384_dual25/75: f_f2 with runtime controller re-pinning BOTH groups to 0.25/0.75
dim768 regression arms from 10.14 kept behind LEGACY=False.
Perf measured teacher-forced on the real val stream; weights cast bf16
(deployment-like), membrane/controller math fp32 (as trained).
Reports: ms/token, tok/s, observed emission rate, weight bytes/token.
"""
import json
import os
import statistics
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.data import make_split, Batcher  # noqa: E402
from ganglion.mixers import GroupedQueryAttention  # noqa: E402
from ganglion.model import build_model  # noqa: E402
from ganglion.utils import build_rope_cache  # noqa: E402
from ganglion.weu import WeightEmissionUnit, WeuSwiGLU  # noqa: E402

DEV = "cuda"
PROMPT, STEPS, REPS = 64, 256, 3
BATCHES = [1, 8]
CKPT_DENSE = "runs/weu_scale/s_a_dense/ckpt.pt"
CKPT_FIRE = "runs/weu_gpu3/s_c_firex/ckpt.pt"
LEGACY = False   # True = rerun the 10.14 dim768 mixer-only table
ARMS_NEW = [
    ("d384_dense", "runs/weu_gpu/w_a_dense/ckpt.pt", None),
    ("d384_mix50", "runs/weu_gpu2/w_g_noexp/ckpt.pt", None),
    ("d384_ffn50", "runs/weu_ffn/f_f1/ckpt.pt", None),
    ("d384_dual50", "runs/weu_ffn/f_f2/ckpt.pt", None),
    ("d384_dual25", "runs/weu_ffn/f_f2/ckpt.pt", 0.25),
    ("d384_dual75", "runs/weu_ffn/f_f2/ckpt.pt", 0.75),
    # rho_ffn sweep sweet-spot arms (doc 10.16), 500-step f_f1 clones
    ("s_r60", "runs/weu_sweep/f_r60/ckpt.pt", None),
    ("s_r70", "runs/weu_sweep/f_r70/ckpt.pt", None),
    ("k_ffn60_2k", "runs/weu_sweep/k_r60/ckpt.pt", None),
    ("k_ffn70_2k", "runs/weu_sweep/k_r70/ckpt.pt", None),
    ("k_ffn35_2k", "runs/weu_sweep/k_r35/ckpt.pt", None),
    ("k_ffn40_2k", "runs/weu_sweep/k_r40/ckpt.pt", None),
    ("k_mix50_2k", "runs/weu_sweep/k_g2k/ckpt.pt", None),
    # 2000-step long-run arms
    ("k_dense2k", "runs/weu_sweep/k_a_dense/ckpt.pt", None),
    ("k_ffn50_2k", "runs/weu_sweep/k_f1/ckpt.pt", None),
    ("k_dual50_2k", "runs/weu_sweep/k_f2/ckpt.pt", None),
]
ARMS_OLD = [
    ("weu_dense", CKPT_DENSE, None),
    ("fire_r50", CKPT_FIRE, None),
    ("knob_r25", CKPT_FIRE, 0.25),
    ("knob_r75", CKPT_FIRE, 0.75),
]
ARMS = ARMS_NEW
BASE_TAG = "d384_dense"
CTRL_EVERY, CTRL_EPS, EMA_M = 10, 0.15, 0.8   # mirrors training controller (decision 4)


def load_bf16(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    meta = json.load(open(ck["cfg"]["bin_prefix"] + ".meta.json"))
    mcfg = dict(ck["cfg"]["model"])
    mcfg.setdefault("vocab", meta["vocab"])
    model = build_model(mcfg).to(DEV)
    model.load_state_dict(ck["model"])
    model.eval()
    n_lin = 0
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            m.weight.data = m.weight.data.to(torch.bfloat16)
            if getattr(m, "bias", None) is not None:
                m.bias.data = m.bias.data.to(torch.bfloat16)
        if isinstance(m, WeightEmissionUnit) and m.mode == "fire":
            n_lin += 1
    return model, ck["cfg"]["bin_prefix"], n_lin


def attach_decode_state(model, max_t):
    """Monkey-patch GQA (KV cache) and fire-mode WEU (held membrane) for L=1 steps.
    Training/eval full-forward paths are untouched."""
    dev = torch.device(DEV)
    weus = []
    for g in (m for m in model.modules() if isinstance(m, GroupedQueryAttention)):
        st = {"k": None, "v": None, "pos": 0}
        cos, sin = build_rope_cache(max_t, g.hd, g.rope_theta, dev)
        assert g.window is None, "window not needed for these arms"

        def fwd(x, g=g, st=st, cos=cos, sin=sin):
            B, L, _ = x.shape
            p0 = st["pos"]
            q = g.q(x).view(B, L, g.h, g.hd).transpose(1, 2)
            k = g.k(x).view(B, L, g.kvh, g.hd).transpose(1, 2)
            v = g.v(x).view(B, L, g.kvh, g.hd).transpose(1, 2)
            c = cos[:, :, p0:p0 + L].to(q.dtype)
            s = sin[:, :, p0:p0 + L].to(q.dtype)
            q = torch.cat([q[..., :g.hd // 2] * c - q[..., g.hd // 2:] * s,
                           q[..., g.hd // 2:] * c + q[..., :g.hd // 2] * s], -1)
            k = torch.cat([k[..., :g.hd // 2] * c - k[..., g.hd // 2:] * s,
                           k[..., g.hd // 2:] * c + k[..., :g.hd // 2] * s], -1)
            if st["k"] is not None:
                k = torch.cat([st["k"], k], dim=2)
                v = torch.cat([st["v"], v], dim=2)
            st["k"], st["v"], st["pos"] = k, v, p0 + L
            if g.kvh != g.h:
                rep = g.h // g.kvh
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            if L > 1:  # prefill: causal within segment against the (empty) prefix
                qidx = torch.arange(p0, p0 + L, device=x.device).view(-1, 1)
                kidx = torch.arange(p0 + L, device=x.device).view(1, -1)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=(kidx <= qidx))
            else:
                y = F.scaled_dot_product_attention(q, k, v)
            y = y.transpose(1, 2).reshape(B, L, g.h * g.hd)
            return g.o(y)
        g.forward = fwd
        g._dec = st
    for m in model.modules():
        if isinstance(m, WeightEmissionUnit) and m.mode == "fire":
            m._dec = {"v": None, "frv": None, "hist": [], "nfired": torch.zeros((), dtype=torch.long, device=dev)}
            m._fwd_i = int(m.fwd.item())   # restore schedule mirror: beta/rho end-of-training

            def fwd(x, m=m):
                return m._fire(x, state=m._dec)
            m.forward = fwd
            weus.append(m)
    return weus


def reset_state(model, weus):
    for g in (m for m in model.modules() if isinstance(m, GroupedQueryAttention)):
        g._dec.update(k=None, v=None, pos=0)
    for w in weus:
        w._dec["v"] = None
        w._dec["hist"] = []


def ctrl_tick(weus, counter, target):
    if target is None:
        return
    if counter % CTRL_EVERY:
        return
    with torch.no_grad():
        for w in weus:
            fr = w._dec["frv"]                      # [B,Bn] this step
            if fr is None:
                continue
            ema = fr.mean(0) if w._dec.get("rho_ema") is None \
                else EMA_M * w._dec["rho_ema"] + (1 - EMA_M) * fr.mean(0)
            w._dec["rho_ema"] = ema
            ratio = (ema / target).clamp(1 / (1 + CTRL_EPS), 1 + CTRL_EPS)
            w.delta.mul_(ratio).clamp_(w.delta_min, w.delta_max)


def run_arm(tag, ckpt, target):
    model, binp, n_weu = load_bf16(ckpt)
    weus = attach_decode_state(model, PROMPT + STEPS + 8)
    _, val = make_split(binp)
    rows = {}

    def acall(x):
        # bf16 weights + autocast: normalizes every linear's input dtype
        # (Ganglion gate deliberately runs x.float() in training code)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x)[0]
    for B in BATCHES:
        vb = Batcher(val, PROMPT + STEPS, B, seed=1234)
        with torch.no_grad():
            # warmup rep (untimed): graph-free eager path, but warms allocator/kernels
            x0 = torch.from_numpy(vb.next()[0][:, :PROMPT + 16]).to(DEV)
            reset_state(model, weus)
            acall(x0[:, :PROMPT])
            for t in range(16):
                acall(x0[:, PROMPT + t: PROMPT + t + 1])
            times = []
            fired = {id(w): torch.zeros((), dtype=torch.float64, device=DEV) for w in weus}
            frv_first_last = None
            hist_mod = next((w for w in reversed(weus) if isinstance(w, WeuSwiGLU)),
                            weus[0] if weus else None)
            for r in range(REPS):
                xp = torch.from_numpy(vb.next()[0][:, :PROMPT + STEPS]).to(DEV)
                reset_state(model, weus)
                acall(xp[:, :PROMPT])
                for w in weus:   # prefill rates are part of the trajectory stats
                    w._dec["hist"].append(w._dec["frv"].detach().clone().float())
                for t in range(STEPS):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    acall(xp[:, PROMPT + t: PROMPT + t + 1])
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1e3)
                    ctrl_tick(weus, r * STEPS + t + PROMPT, target)
                    for w in weus:
                        w._dec["hist"].append(w._dec["frv"].detach().clone())
                        fired[id(w)] += w._dec["frv"].sum() * B   # frv is batch-mean
                frv_first_last = torch.stack(hist_mod._dec["hist"]).cpu() if hist_mod else None
            tokens = REPS * STEPS
            med = statistics.median(times)
            p95 = sorted(times)[int(0.95 * len(times))]
            rho = {id(w): fired[id(w)].item() / (tokens * B * w.Bn) for w in weus}
            rows[B] = {"ms_med": med, "ms_p95": p95, "tps": 1000.0 / med, "rho": rho,
                       "burst": burst_stats(frv_first_last) if hist_mod is not None else None}
            r_ffn = [rho[id(w)] for w in weus if isinstance(w, WeuSwiGLU)]
            r_mix = [rho[id(w)] for w in weus if not isinstance(w, WeuSwiGLU)]
            rows[B]["rho_ffn"] = sum(r_ffn) / len(r_ffn) if r_ffn else None
            rows[B]["rho_mix"] = sum(r_mix) / len(r_mix) if r_mix else None
            print(f"{tag} B={B}: med {med:.2f}ms  p95 {p95:.2f}ms  tok/s {1000/med:.1f}  "
                  f"rho_mix={rows[B]['rho_mix'] and round(rows[B]['rho_mix'], 3)}  "
                  f"rho_ffn={rows[B]['rho_ffn'] and round(rows[B]['rho_ffn'], 3)}", flush=True)
    # weight bytes/token (bf16): fixed = params outside every emittable pool;
    # each pool adds (observed or full) rho x Bn x block-bytes per token.
    ws_all = [m for m in model.modules() if isinstance(m, WeightEmissionUnit)]
    tot_p = sum(p.numel() for p in model.parameters())

    def pool_params(w):
        if isinstance(w, WeuSwiGLU):
            return (w.gate.weight.numel() + w.up.weight.numel() + w.down.weight.numel(),
                    2 * 3 * w.G * w.dim)                    # gate rows + up rows + down cols
        return (w.lin.weight.numel() + w.lin.bias.numel(),
                2 * w.G * w.dim + 2 * w.G)                  # lin cols + bias slice

    weu_lin = sum(pool_params(w)[0] for w in ws_all)
    route_p = sum(w.route.weight.numel() for w in ws_all)
    lam_p = sum(w.lam_logit.numel() + 1 for w in ws_all)   # lam + alpha scalars
    fixed = 2 * (tot_p - weu_lin - route_p - lam_p)
    # route weights are read by fire-mode modules only (dense path skips route)
    route_read = 2 * sum(w.route.weight.numel() for w in ws_all if w.mode == "fire")
    pools = [(w, pool_params(w)[1]) for w in ws_all]
    out = {"tag": tag, "ckpt": ckpt, "target": target,
           "fixed_mb_per_step": fixed / 2**20}
    for B, r in rows.items():
        weu_tok = 0.0
        for w, blk in pools:
            rv = r["rho"].get(id(w))
            weu_tok += (1.0 if rv is None else rv) * w.Bn * blk
        r["mb_per_tok"] = (fixed / B + route_read / B + weu_tok) / 2**20
        r.pop("rho")   # id-keyed map is not json; per-group means stay
    out["by_batch"] = rows
    del model
    torch.cuda.empty_cache()
    return out


def burst_stats(h):
    """h: [T,B,Bn] fire flags -> mean run length of consecutive emissions per block."""
    f = (h > 0).to(torch.uint8)
    if f.dim() == 2:      # weu.py reports [T,Bn] (batch-mean per-block rate)
        f = f.unsqueeze(1)
    fb = f.float()
    pad = torch.cat([torch.zeros(1, f.shape[1], f.shape[2]), fb])
    onset = ((pad[1:] > 0) & (pad[:-1] == 0)).sum().item()
    run = fb.sum().item()
    return {"mean_burst": (run / onset) if onset else None, "blocks_active_frac": fb.mean().item()}


def equivalence_check(ckpt=CKPT_FIRE):
    """Patched L=1 decode (membrane held) must reproduce the full-sequence eval
    forward position-by-position. fp32, no bf16 cast, one real sequence."""
    ck = torch.load(ckpt, map_location=DEV, weights_only=False)
    meta = json.load(open(ck["cfg"]["bin_prefix"] + ".meta.json"))
    mcfg = dict(ck["cfg"]["model"])
    mcfg.setdefault("vocab", meta["vocab"])
    _, val = make_split(ck["cfg"]["bin_prefix"])
    x = torch.from_numpy(Batcher(val, 96, 1, seed=7).next()[0]).to(DEV)
    m0 = build_model(mcfg).to(DEV).eval()
    m0.load_state_dict(ck["model"])
    m1 = build_model(mcfg).to(DEV).eval()
    m1.load_state_dict(ck["model"])
    for m in m0.modules():   # reference must also sit at end-of-training beta/rho
        if isinstance(m, WeightEmissionUnit):
            m._fwd_i = int(m.fwd.item())
    with torch.no_grad():
        full = m0(x)[0][:, 63:, :]
        weus = attach_decode_state(m1, 128)
        reset_state(m1, weus)
        outs = [m1(x[:, :64])[0][:, -1:, :]]
        for t in range(64, 96):
            outs.append(m1(x[:, t:t + 1])[0])
        dec = torch.cat(outs, 1)
        diff = (full - dec).abs().max().item()
        match = (full.argmax(-1) == dec.argmax(-1)).float().mean().item()
    print(f"equivalence: max|logit diff| = {diff:.2e}  argmax match = {match:.4f}", flush=True)
    assert diff < 5e-3 and match > 0.98, "decode path diverges from full forward"
    del m0, m1
    torch.cuda.empty_cache()
    return {"max_diff": diff, "argmax_match": match}


def main():
    torch.manual_seed(0)
    argv = sys.argv[1:]
    out_dir = "runs/weu_decode_ffn"
    for a in argv[:]:
        if a.startswith("--out="):
            out_dir = a.split("=", 1)[1]
            argv.remove(a)
    arms = ARMS_OLD if LEGACY else ARMS_NEW
    if argv:                   # subset by tag, for quick kernel-port checks
        sel = set(argv)
        arms = [a for a in arms if a[0] in sel]
    base_tag = ("weu_dense" if LEGACY else
                next((a[0] for a in arms if a[0] in (BASE_TAG, "k_dense2k")), BASE_TAG))
    res = {"arms": []}
    if not LEGACY:
        res["equiv_mix768"] = equivalence_check()
        if os.path.exists("runs/weu_ffn/f_f2/ckpt.pt"):
            res["equiv_dual384"] = equivalence_check("runs/weu_ffn/f_f2/ckpt.pt")
    for tag, ckpt, target in arms:
        res["arms"].append(run_arm(tag, ckpt, target))
    if not any(a["tag"] == base_tag for a in res["arms"]):
        btag, bckpt, btgt = next(a for a in (ARMS_OLD if LEGACY else ARMS_NEW)
                                 if a[0] == base_tag)
        barr = run_arm(btag, bckpt, btgt)
        res["arms"].append(barr)
    base = {B: a["by_batch"][B]["ms_med"] for a in res["arms"] if a["tag"] == base_tag
            for B in BATCHES}
    for a in res["arms"]:
        for B, r in a["by_batch"].items():
            r["vs_dense_x"] = base[B] / r["ms_med"]
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(f"{out_dir}/summary.json", "w"), indent=1)
    print(json.dumps(res["arms"], indent=1))
    print("saved", f"{out_dir}/summary.json")


if __name__ == "__main__":
    main()
