"""B>1 batched decode with dynamic block firing: the ragged-batch problem.

GPU-resident skip at B=1 is a loss (10.25); at large B dense FFN becomes
compute-bound, so skipping blocks saves FLOPs -- IF the grouped execution
(gather fired tokens per block -> GEMM -> scatter) beats dense GEMM.
Arms per batch size:
  dense   : x @ W per layer, all tokens all rows
  mask    : dense GEMM then zero masked outputs (saves nothing, control)
  grouped : per block, tokens that fire it are gathered into a fixed-capacity
            buffer [cap, dim] and GEMMs run at cap rows (MoE-style padding);
            cap = ceil(B * rho * over), over absorbs imbalance
Same fired maps for grouped/mask so math is comparable. B=1 arm included to
re-anchor against 10.25.
"""
import json
import math
import os
import time

import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
DEV = "cuda"
BLOCK = 128
DIM, HID, L = 1024, 2816, 8
BATCHES = [1, 4, 8, 16, 32, 64, 128]
TOKENS = 40


def make(seed=0):
    g = torch.Generator().manual_seed(seed)
    wq = (torch.randn(L, HID, DIM, generator=g) * 0.02).half().to(DEV)
    wk = (torch.randn(L, HID, DIM, generator=g) * 0.02).half().to(DEV)
    wv = (torch.randn(L, HID, DIM, generator=g) * 0.02).half().to(DEV)
    return wq, wk, wv


def fired_maps(B, rho, seed=7):
    """[L, B, BN] bool: does token b of layer l fire block n?"""
    rng = torch.Generator().manual_seed(seed)
    BN = HID // BLOCK
    k = int(round(BN * rho))
    out = []
    for _ in range(L):
        m = torch.zeros(B, BN, dtype=torch.bool)
        for b in range(B):
            idx = torch.randperm(BN, generator=rng)[:k]
            m[b, idx] = True
        out.append(m.to(DEV))
    return out


def dense(x, w):
    for l in range(L):
        h = F.silu(x @ w[0][l].t()) * (x @ w[1][l].t())
        x = x + h @ w[2][l]
    return x


def masked(x, w, maps):
    B = x.shape[0]
    BN = HID // BLOCK
    for l in range(L):
        g = F.silu(x @ w[0][l].t()).view(B, BN, BLOCK)
        h = g * (x @ w[1][l].t()).view(B, BN, BLOCK)
        h = h * maps[l].unsqueeze(-1)          # mask: saves nothing
        x = x + h.view(B, HID) @ w[2][l]
    return x


def grouped(x, w, maps, cap):
    B = x.shape[0]
    BN = HID // BLOCK
    for l in range(L):
        y = torch.zeros_like(x)
        for n in range(BN):
            sel = maps[l][:, n].nonzero(as_tuple=True)[0]
            ns = sel.shape[0]
            if ns == 0:
                continue
            ns = min(ns, cap)
            xs = x.index_select(0, sel[:ns])   # [cap<=, dim]
            s = slice(n * BLOCK, (n + 1) * BLOCK)
            g = F.silu(xs @ w[0][l][s].t()) * (xs @ w[1][l][s].t())
            y.index_add_(0, sel[:ns], g @ w[2][l][s])
        x = x + y
    return x


def measure(fn):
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
    w = make()
    out = {"dim": DIM, "hid": HID, "layers": L, "block": BLOCK, "rows": []}
    for B in BATCHES:
        x0 = (torch.randn(B, DIM, device=DEV) * 0.1).half()
        m50 = fired_maps(B, 0.5, seed=B)
        cap = math.ceil(B * 0.5 * 1.3)
        d = measure(lambda: dense(x0.clone(), w))
        msk = measure(lambda: masked(x0.clone(), w, m50))
        g50 = measure(lambda: grouped(x0.clone(), w, m50, cap))
        g35 = measure(lambda: grouped(x0.clone(), w, fired_maps(B, 0.35, seed=B),
                                      math.ceil(B * 0.35 * 1.3)))
        row = {"B": B, "dense_ms": round(d, 3), "mask_ms": round(msk, 3),
               "grp50_ms": round(g50, 3), "grp50_x": round(d / g50, 3),
               "grp35_ms": round(g35, 3), "grp35_x": round(d / g35, 3)}
        # sanity: grouped vs dense output gap (masked math equivalence)
        with torch.no_grad():
            od = masked(x0.clone(), w, m50)
            og = grouped(x0.clone(), w, m50, cap)
            row["max_rel_err"] = round(float((od - og).norm() / od.norm()), 4)
        out["rows"].append(row)
        print(json.dumps(row), flush=True)
    os.makedirs("runs/weu_batch_route", exist_ok=True)
    with open("runs/weu_batch_route/summary.json", "w") as f:
        json.dump(out, f, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
