"""CPU decode bench: does WEU block emission convert saved bytes to time?

Stack of SwiGLU FFN layers (the byte pool the operator gates), single-token
GEMV decode (B=1). Variants per size:
  dense_lin  : F.linear per layer (what a user runs today, best dense impl)
  dense_loop : block-loop over ALL blocks (loop-overhead control)
  skip50     : block-loop, fire rho=0.5 blocks only (the operator, CPU path)
  skip35     : block-loop, fire rho=0.35
Row layouts keep every block contiguous (down stored as [hidden, dim]), so a
skipped block's bytes are never touched -- no gather copies.
"""
import json
import os
import time

import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
THREADS = 8
torch.set_num_threads(THREADS)

SIZES = {
    "S_0.07B": dict(dim=1024, hidden=2816, layers=8),
    "M_0.55B": dict(dim=2048, hidden=5632, layers=16),
    "L_1.11B": dict(dim=2048, hidden=5632, layers=32),
}
BLOCK = 128
RHO = {"skip50": 0.5, "skip35": 0.35}
TOKENS = 48


def make_stack(cfg, seed=0):
    g = torch.Generator().manual_seed(seed)
    dim, hid, L = cfg["dim"], cfg["hidden"], cfg["layers"]
    layers = []
    for _ in range(L):
        wq = torch.randn(hid, dim, generator=g) * 0.02
        wk = torch.randn(hid, dim, generator=g) * 0.02
        wv = torch.randn(hid, dim, generator=g) * 0.02   # down^T layout: [hidden, dim]
        layers.append((wq, wk, wv))
    return layers


def fired_blocks(Bn, k, rng):
    idx = torch.randperm(Bn, generator=rng)[:k]
    return sorted(idx.tolist())


def run_layer(x, wq, wk, wv, blocks):
    # x: [dim]; blocks: list of (slice) row ranges, or None => all
    G = BLOCK
    hid = wq.shape[0]
    if blocks is None:
        blocks = list(range(hid // G))
    y = torch.zeros_like(x)
    for b in blocks:
        s = slice(b * G, (b + 1) * G)
        g = F.silu(torch.mv(wq[s], x))
        h = g * torch.mv(wk[s], x)
        y += torch.mv(wv[s].t(), h)
    return y


def bench_token(layers, mode, x0, fired):
    x = x0
    for l, (wq, wk, wv) in enumerate(layers):
        if mode == "dense_lin":
            g = F.silu(F.linear(x, wq))
            h = g * F.linear(x, wk)
            x = x + h @ wv                   # h[hidden] @ wv[hidden,dim] -> [dim]
        else:
            blocks = None if mode == "dense_loop" else fired[l]
            x = x + run_layer(x, wq, wk, wv, blocks)
    return x


def calib_memcpy(nbytes=2 << 30):
    a = torch.empty(nbytes // 4, dtype=torch.float32)
    a.normal_()
    best = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        b = a.clone()
        dt = time.perf_counter() - t0
        del b
        best = max(best, 2 * nbytes / dt / 1e9)   # read+write traffic
    return best


def measure(layers, x0, mode, fired, tokens=TOKENS):
    for _ in range(3):
        bench_token(layers, mode, x0, fired)
    ts = []
    for i in range(tokens):
        t0 = time.perf_counter()
        bench_token(layers, mode, x0, fired)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2] * 1e3


def main():
    out = {"threads": THREADS, "block": BLOCK, "tokens": TOKENS}
    out["memcpy_gbps"] = round(calib_memcpy(), 2)
    res = []
    for name, cfg in SIZES.items():
        layers = make_stack(cfg)
        dim = cfg["dim"]
        x0 = torch.randn(dim) * 0.1
        rng = torch.Generator().manual_seed(7)
        Bn = cfg["hidden"] // BLOCK
        fired_all = {}
        for mode, rho in RHO.items():
            k = int(round(Bn * rho))
            fired_all[mode] = [fired_blocks(Bn, k, rng)
                               for _ in range(cfg["layers"])]
        fbytes = 3 * cfg["hidden"] * dim * 4 * cfg["layers"] / 2**30
        row = {"size": name, "gb_per_tok_dense": round(fbytes, 3)}
        row["dense_lin_ms"] = round(measure(layers, x0, "dense_lin", None), 3)
        row["dense_loop_ms"] = round(measure(layers, x0, "dense_loop", None), 3)
        for mode in RHO:
            ms = measure(layers, x0, mode, fired_all[mode])
            eff = fbytes * (1 if mode == "dense" else RHO[mode]) / (ms / 1e3)
            row[mode + "_ms"] = round(ms, 3)
            row[mode + "_vs_dense_x"] = round(row["dense_lin_ms"] / ms, 3)
            row[mode + "_streamed_gbps"] = round(eff, 1)
        row["dense_gbps"] = round(fbytes / (row["dense_lin_ms"] / 1e3), 1)
        res.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del layers
    out["rows"] = res
    os.makedirs("runs/weu_cpu_bench", exist_ok=True)
    json.dump(out, open("runs/weu_cpu_bench/summary.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
