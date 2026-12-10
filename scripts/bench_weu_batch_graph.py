"""C-part-2: B>1 block-grouped routing under CUDA Graph = GPU-side floor.

Clean eager run (runs/weu_batch_route_clean.log): naive per-block torch
grouped loses x0.03~0.09 everywhere -- Python launch tax (528+ kernels).
Question here: after the tax is removed by CUDA Graph, does block-grouped
beat dense at any (B, dim)? Fixed-capacity padding makes shapes static so
the whole grouped pass is graph-capturable. Also re-anchors dense and the
B=1 sparse arm under graph for a like-for-like floor comparison.

Geometry: dim1024/L8 (3060-friendly) and dim4096/L4 FFN-only, fp16.
"""
import json
import math
import time

import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
DEV = "cuda"
BLOCK = 128
REPS = 40


def make(dim, hid, nl, seed=0):
    g = torch.Generator().manual_seed(seed)
    return ((torch.randn(nl, hid, dim, generator=g) * 0.02).half().to(DEV),
            (torch.randn(nl, hid, dim, generator=g) * 0.02).half().to(DEV),
            (torch.randn(nl, hid, dim, generator=g) * 0.02).half().to(DEV))


def fired_maps(B, rho, seed):
    """[L, BN, cap] int64 token indices (padded with 0) + [L, BN, cap, 1] valid mask."""
    raise NotImplementedError


def build_grouped_plan(maps50, B, hid, dim, nl, cap):
    """maps50: list[L] of [B, BN] bool -> idx [L,BN,cap] int64, val [L,BN,cap,1] half"""
    BN = hid // BLOCK
    idx = torch.zeros(nl, BN, cap, dtype=torch.long)
    val = torch.zeros(nl, BN, cap, 1, dtype=torch.float16)
    for l in range(nl):
        for n in range(BN):
            sel = maps50[l][:, n].nonzero(as_tuple=True)[0]
            ns = min(sel.shape[0], cap)
            if ns:
                idx[l, n, :ns] = sel[:ns]
                val[l, n, :ns, 0] = 1.0
    return idx.to(DEV), val.to(DEV)


def dense_fwd(x, w, nl):
    for l in range(nl):
        h = F.silu(x @ w[0][l].t()) * (x @ w[1][l].t())
        x = x + h @ w[2][l]
    return x


def grouped_fwd(x, w, idx, val, nl, hid, dim, cap):
    BN = hid // BLOCK
    y = torch.zeros_like(x)
    for l in range(nl):
        for n in range(BN):
            i = idx[l, n]
            xs = x.index_select(0, i)
            s = slice(n * BLOCK, (n + 1) * BLOCK)
            g = F.silu(xs @ w[0][l][s].t()) * (xs @ w[1][l][s].t())
            y.index_add_(0, i, (g @ w[2][l][s]) * val[l, n])
        x = y
        y = torch.zeros_like(x)
    return x


def bench_graph(fn):
    """returns ms per call, GPU-side floor (graph replay)"""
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


def run_cfg(dim, nl, hid, rho):
    w = make(dim, hid, nl)
    BN = hid // BLOCK
    rows = []
    for B in (1, 16, 64, 128):
        rng = torch.Generator().manual_seed(B * 7 + dim)
        k = int(round(BN * rho))
        maps = []
        for _ in range(nl):
            m = torch.zeros(B, BN, dtype=torch.bool)
            for b in range(B):
                m[b, torch.randperm(BN, generator=rng)[:k]] = True
            maps.append(m)
        x0 = (torch.randn(B, dim, device=DEV) * 0.1).half()
        d_ms = bench_graph(lambda: dense_fwd(x0, w, nl))
        cap = max(B, 1)
        idx, val = build_grouped_plan(maps, B, hid, dim, nl, cap)
        y = torch.zeros_like(x0)

        def gf():
            y.zero_()
            # x fixed input; accumulate into y; final answer x+y (bench the pass only)
            grouped_fwd_inplace(x0, w, idx, val, y, nl, hid, dim)
        g_ms = bench_graph(gf)
        rows.append({"B": B, "dense_graph_ms": round(d_ms, 3),
                     "grouped_graph_ms": round(g_ms, 3),
                     "grouped_x": round(d_ms / g_ms, 3)})
        print(json.dumps({"dim": dim, "nl": nl, "hid": hid, "rho": rho, **rows[-1]}), flush=True)
    return rows


def grouped_fwd_inplace(x, w, idx, val, y, nl, hid, dim):
    """accumulate x + sum_blocks(...) into y (y pre-zeroed)."""
    BN = hid // BLOCK
    acc = x.clone()
    for l in range(nl):
        yy = torch.zeros_like(acc)
        for n in range(BN):
            i = idx[l, n]
            xs = acc.index_select(0, i)
            s = slice(n * BLOCK, (n + 1) * BLOCK)
            g = F.silu(xs @ w[0][l][s].t()) * (xs @ w[1][l][s].t())
            yy.index_add_(0, i, (g @ w[2][l][s]) * val[l, n])
        acc = acc + yy
    y.copy_(acc)


if __name__ == "__main__":
    out = {}
    for dim, nl, hid in ((1024, 8, 2816), (4096, 4, 11008 // 4)):
        for rho in (0.5, 0.35):
            out[f"dim{dim}_L{nl}_r{int(rho*100)}"] = run_cfg(dim, nl, hid, rho)
    with open("runs/weu_batch_graph/summary.json", "w") as f:
        json.dump(out, f, indent=1)
    print("done", flush=True)
