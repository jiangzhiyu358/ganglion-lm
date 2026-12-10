"""Offload decode bench: model exceeds VRAM, weights stream CPU->GPU per token.

A SwiGLU FFN stack bigger than free VRAM lives in pinned host RAM. Each decoded
token must pull its FFN weights over PCIe. Dense = every block streamed.
skip50/skip35 = WEU emission gate, only rho-fraction of blocks cross PCIe.
Question: does saved bytes convert to time again once PCIe (~20GB/s) replaces
HBM (~360GB/s) as the pipe, i.e. does the CPU verdict carry into GPU-offload?
"""
import json
import time

import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
assert torch.cuda.is_available()
DEV = "cuda"
BLOCK = 128
LAYERS = 24
DIM = 2048
HID = 5632
BN = HID // BLOCK          # 44 blocks per matrix
RHO = {"skip50": 0.5, "skip35": 0.35}
TOKENS = 16

total_b, free_b = torch.cuda.mem_get_info()
print(f"vram total {total_b/2**30:.2f} GiB, free {free_b/2**30:.2f} GiB", flush=True)


def calib_pcie(nbytes=1 << 30):
    a = torch.empty(nbytes // 4, dtype=torch.float32, pin_memory=True)
    a.normal_()
    best = 0.0
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        b = a.to(DEV, non_blocking=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        del b
        best = max(best, nbytes / dt / 1e9)
    return best


def make_stack(seed=0):
    g = torch.Generator().manual_seed(seed)
    wq = torch.randn(LAYERS, HID, DIM, generator=g, pin_memory=True) * 0.02
    wk = torch.randn(LAYERS, HID, DIM, generator=g, pin_memory=True) * 0.02
    wv = torch.randn(LAYERS, HID, DIM, generator=g, pin_memory=True) * 0.02
    return wq, wk, wv


def fired_map(rho, seed=7):
    rng = torch.Generator().manual_seed(seed)
    k = int(round(BN * rho))
    return [sorted(torch.randperm(BN, generator=rng)[:k].tolist())
                   for _ in range(LAYERS)]


def token_dense(x0, w):
    wq, wk, wv = w
    x = x0
    for l in range(LAYERS):
        dq = wq[l].to(DEV); dk = wk[l].to(DEV); dv = wv[l].to(DEV)
        h = F.silu(F.linear(x, dq)) * F.linear(x, dk)
        x = torch.addmv(x, dv.t(), h)
        del dq, dk, dv
    return x


def token_skip(x0, w, blocks):
    wq, wk, wv = w
    x = x0
    G = BLOCK
    for l in range(LAYERS):
        acc = torch.zeros_like(x)
        for b in blocks[l]:
            s = slice(b * G, (b + 1) * G)
            g = F.silu(torch.mv(wq[l][s].to(DEV), x))
            h = g * torch.mv(wk[l][s].to(DEV), x)
            acc = torch.addmv(acc, wv[l][s].to(DEV).t(), h)
        x = x + acc
    return x


def measure(fn, x0, tokens=TOKENS):
    fn(x0)
    torch.cuda.synchronize()
    ts = []
    for _ in range(tokens):
        t0 = time.perf_counter()
        fn(x0)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2] * 1e3


def main():
    gbps = calib_pcie()
    out = {"pcie_gbps": round(gbps, 1), "vram_free_gib": round(free_b / 2**30, 2),
           "block": BLOCK, "layers": LAYERS, "tokens": TOKENS}
    w = make_stack()
    gb_tok = 3 * LAYERS * HID * DIM * 4 / 2**30
    x0 = (torch.randn(DIM, device=DEV) * 0.1)
    row = {"gb_per_tok_dense": round(gb_tok, 3)}
    ms = measure(lambda xx: token_dense(xx, w), x0)
    row["dense_ms"] = round(ms, 2)
    row["dense_stream_gbps"] = round(gb_tok / (ms / 1e3), 1)
    for mode, rho in RHO.items():
        blocks = fired_map(rho)
        m2 = measure(lambda xx: token_skip(xx, w, blocks), x0)
        row[mode + "_ms"] = round(m2, 2)
        row[mode + "_vs_dense_x"] = round(ms / m2, 3)
        eff = gb_tok * rho / (m2 / 1e3)
        row[mode + "_stream_gbps"] = round(eff, 1)
        row[mode + "_realize"] = round((ms / m2) / (1 / rho), 3)
    out["row"] = row
    print(json.dumps(out, ensure_ascii=False), flush=True)
    import os
    os.makedirs("runs/weu_offload_bench", exist_ok=True)
    json.dump(out, open("runs/weu_offload_bench/summary.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
