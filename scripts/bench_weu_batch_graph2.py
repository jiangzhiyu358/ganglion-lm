"""C re-test: B>1 block-grouped routing under CUDA Graph, fixed capacity.

Why redo: bench_weu_batch_graph.py padded every block-GEMM to cap=B rows
(bug: cap = max(B,1)), so the "grouped" arm burned the SAME FLOPs as dense
and only paid extra kernel tax. The x0.10~0.36 verdict was an artifact.
Also hid=2752 did not divide by block size -> tail rows silently skipped.

Correct design: static capacity cap = ceil(rho*B*imb); padded rows repeat
token 0 and contribute exactly zero because silu(0)*0 = 0 (index_add_
duplicates sum to the same zero, no val mask needed).
Multi-level grid so the verdict is not a point measurement:
  B in {64,128,256,512,1024}, block in {128,256},
  geo: dim1024/L8/hid2816 and dim4096/L4/hid2816, rho in {0.5,0.35}.
Mechanism: grouped ~= floor(nl*BN*k) + rho*dense_time; dense ~= f(B).
Crossover B* = floor / ((1-rho) * dense_per_tok). Scan to find it or
prove it is far.
"""
import json
import math
import os
import time

import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
DEV = "cuda"
REPS = 30
IMB = 1.25  # capacity slack for per-block load imbalance


def make(dim, hid, nl, seed=0):
    g = torch.Generator().manual_seed(seed)
    return ((torch.randn(nl, hid, dim, generator=g) * 0.02).half().to(DEV),
            (torch.randn(nl, hid, dim, generator=g) * 0.02).half().to(DEV),
            (torch.randn(nl, hid, dim, generator=g) * 0.02).half().to(DEV))


def dense_fwd(x, w, nl):
    for l in range(nl):
        h = F.silu(x @ w[0][l].t()) * (x @ w[1][l].t())
        x = x + h @ w[2][l]
    return x


def fired_maps(B, nl, BN, rho, seed):
    rng = torch.Generator().manual_seed(seed)
    k = int(round(BN * rho))
    maps = []
    for _ in range(nl):
        m = torch.zeros(B, BN, dtype=torch.bool)
        for b in range(B):
            m[b, torch.randperm(BN, generator=rng)[:k]] = True
        maps.append(m.to(DEV))
    return maps


def make_plan(maps, nl, BN, cap, B):
    # pad slot points at row index B == the always-zero dummy row, so padded
    # rows contribute EXACT zero (silu(0)*0 = 0). Padding with token 0 would
    # inject a ghost request into every block (wrong math, fake extra work).
    idx = torch.full((nl, BN, cap), B, dtype=torch.long)
    trunc = tot = 0
    for l in range(nl):
        for n in range(BN):
            sel = maps[l][:, n].nonzero(as_tuple=True)[0]
            tot += sel.shape[0]
            if sel.shape[0] > cap:
                trunc += sel.shape[0] - cap
                sel = sel[:cap]
            idx[l, n, :sel.shape[0]] = sel.cpu()
    return idx.to(DEV), trunc, tot


def grouped_fwd(x0, w, idx, y, nl, BN, block, dim):
    acc = x0  # x0 has B+1 rows, row B is zero dummy
    for l in range(nl):
        yy = torch.zeros_like(acc)
        for n in range(BN):
            i = idx[l, n]
            xs = acc.index_select(0, i)
            s = slice(n * block, (n + 1) * block)
            g = F.silu(xs @ w[0][l][s].t()) * (xs @ w[1][l][s].t())
            yy.index_add_(0, i, g @ w[2][l][s])
        acc = acc + yy
    y.copy_(acc)


def ref_masked(x0, w, maps, nl, BN, block):
    """fp32 reference: dense math, outputs of unfired blocks zeroed."""
    x = x0.float()
    for l in range(nl):
        g = F.silu(x @ w[0][l].t().float())
        h = g * (x @ w[1][l].t().float())
        hm = h.view(x.shape[0], BN, block) * maps[l].unsqueeze(-1).float()
        x = x + hm.view(x.shape[0], BN * block) @ w[2][l].float()
    return x


def bench_graph(fn):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(st)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        fn()
    for _ in range(3):
        gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        gr.replay()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2] * 1e3


def run_cfg(dim, nl, hid, block, rho, out):
    assert hid % block == 0, (hid, block)
    BN = hid // block
    w = make(dim, hid, nl)
    for B in (64, 128, 256, 512, 1024):
        maps = fired_maps(B, nl, BN, rho, seed=B * 7 + dim + block)
        cap = min(B, max(1, math.ceil(B * rho * IMB)))
        idx, trunc, tot = make_plan(maps, nl, BN, cap, B)
        x0 = (torch.randn(B + 1, dim, device=DEV) * 0.1).half()
        x0[B].zero_()  # dummy row for padded slots
        d_ms = bench_graph(lambda: dense_fwd(x0, w, nl))
        y = torch.zeros_like(x0)
        g_ms = bench_graph(lambda: grouped_fwd(x0, w, idx, y, nl, BN, block, dim))
        err = None
        if B <= 256:
            with torch.no_grad():
                ref = ref_masked(x0[:B], w, maps, nl, BN, block)
                err = round(float((y[:B].float() - ref).norm() / ref.norm()), 5)
        row = {"B": B, "cap": cap, "dense_graph_ms": round(d_ms, 3),
               "grouped_graph_ms": round(g_ms, 3),
               "grouped_x": round(d_ms / g_ms, 3),
               "trunc_frac": round(trunc / tot, 4) if tot else 0.0,
               "rel_err": err}
        out.append(row)
        print(json.dumps({"dim": dim, "nl": nl, "hid": hid, "block": block,
                          "rho": rho, **row}), flush=True)
        del maps, idx, x0, y
        torch.cuda.empty_cache()
    del w
    torch.cuda.empty_cache()


if __name__ == "__main__":
    out = {}
    for dim, nl, hid in ((1024, 8, 2816), (4096, 4, 2816)):
        for block in (128, 256):
            for rho in (0.5, 0.35):
                key = f"dim{dim}_L{nl}_b{block}_r{int(rho * 100)}"
                out[key] = []
                run_cfg(dim, nl, hid, block, rho, out[key])
    os.makedirs("runs/weu_batch_graph2", exist_ok=True)
    with open("runs/weu_batch_graph2/summary.json", "w") as f:
        json.dump(out, f, indent=1)
    print("done", flush=True)
