"""GPU-resident decode across model scales: does the emission tax shrink?

fp32-verdict (10.19/10.20): dim512-768 toy model, skip50 = x0.77, blamed on
overhead-bound (FFN stream bytes = 0.18% of step). Question: as dim grows,
per-block GEMV time grows linearly while the per-kernel floor is constant,
so the tax should amortize. Measure dense vs skip at fixed scale series,
CUDA-graphed so Python launch tax is stripped -- GPU floor only.
"""
import json
import os
import time

import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
DEV = "cuda"
BLOCK = 128
TOKENS = 64
SIZES = [
    ("dim512_L8", 512, 1408, 8),
    ("dim1024_L8", 1024, 2816, 8),
    ("dim2048_L16", 2048, 5632, 16),
    ("dim4096_L8", 4096, 11008, 8),
    ("dim6144_L6", 6144, 4096, 6),
    ("dim8192_L4", 8192, 4096, 4),
]
print(torch.cuda.get_device_name(0), flush=True)


def make(dim, hid, L, seed=0):
    g = torch.Generator().manual_seed(seed)
    wq = (torch.randn(L, hid, dim, generator=g) * 0.02).half().to(DEV)
    wk = (torch.randn(L, hid, dim, generator=g) * 0.02).half().to(DEV)
    wv = (torch.randn(L, hid, dim, generator=g) * 0.02).half().to(DEV)
    return wq, wk, wv


def fired_map(BN, rho, L, seed=7):
    rng = torch.Generator().manual_seed(seed)
    k = int(round(BN * rho))
    return [sorted(torch.randperm(BN, generator=rng)[:k].tolist()) for _ in range(L)]


def fwd_dense(x, w, L):
    wq, wk, wv = w
    for l in range(L):
        h = F.silu(F.linear(x, wq[l])) * F.linear(x, wk[l])
        x = torch.addmv(x, wv[l].t(), h)
    return x


def fwd_skip(x, w, L, fired):
    wq, wk, wv = w
    for l in range(L):
        y = torch.zeros_like(x)
        for b in fired[l]:
            s = slice(b * BLOCK, (b + 1) * BLOCK)
            g = F.silu(torch.mv(wq[l][s], x))
            h = g * torch.mv(wk[l][s], x)
            y = torch.addmv(y, wv[l][s].t(), h)
        x = x + y
    return x


def capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        fn()
    return gr


def measure(fn, graphed=True):
    if graphed:
        gr = capture(fn)
        for _ in range(3):
            gr.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(TOKENS):
            t0 = time.perf_counter()
            gr.replay()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    else:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(TOKENS):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2] * 1e3


def main():
    out = {"block": BLOCK, "tokens": TOKENS, "dtype": "fp16",
           "mode": "cuda_graph (python tax stripped)", "rows": []}
    for name, dim, hid, L in SIZES:
        w = make(dim, hid, L)
        x0 = (torch.randn(dim, device=DEV) * 0.1).half()
        BN = hid // BLOCK
        g50 = fired_map(BN, 0.5, L)
        g35 = fired_map(BN, 0.35, L)
        gb = 3 * hid * dim * 2 * L / 2**30
        row = {"size": name, "gb_per_tok": round(gb, 3)}
        for tag in ("graph", "eager"):
            m = (tag == "graph")
            d = measure(lambda: fwd_dense(x0, w, L), m)
            s50 = measure(lambda: fwd_skip(x0, w, L, g50), m)
            s35 = measure(lambda: fwd_skip(x0, w, L, g35), m)
            row[f"dense_{tag}_ms"] = round(d, 3)
            row[f"s50_{tag}_x"] = round(d / s50, 3)
            row[f"s35_{tag}_x"] = round(d / s35, 3)
        row["dense_stream_gbps"] = round(gb / (row["dense_graph_ms"] / 1e3), 1)
        out["rows"].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del w
        torch.cuda.empty_cache()
    os.makedirs("runs/weu_gpu_scale", exist_ok=True)
    with open("runs/weu_gpu_scale/summary.json", "w") as f:
        json.dump(out, f, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
