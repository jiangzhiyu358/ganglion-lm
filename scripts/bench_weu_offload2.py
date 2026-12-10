"""Offload decode v2: pipeline the PCIe transfer so latency is hidden.

v1 verdict was latency-bound: 1584 tiny H2D calls per token, ~250us each,
swallowed the byte savings. v2 compares two shipping-grade strategies:
  dense_pipe : one big H2D per matrix, double-buffered, copy overlaps compute
  batched    : CPU-side gather of fired blocks into a staging buffer, ONE
               H2D per matrix per layer (the operator only decides which RAM
               rows cross the wire; the wire itself stays coarse-grained)
If batched converts bytes->time at PCIe rates, WEU works in offload mode.
"""
import json
import os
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
BN = HID // BLOCK
RHO = {"b50": 0.5, "b35": 0.35}
TOKENS = 16
ROWS = BLOCK * DIM


def make_stack(seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(LAYERS, HID, DIM, generator=g, pin_memory=True) * 0.02
                 for _ in range(3))


def fired_map(rho, seed=7):
    rng = torch.Generator().manual_seed(seed)
    k = int(round(BN * rho))
    return [sorted(torch.randperm(BN, generator=rng)[:k].tolist())
            for _ in range(LAYERS)]


def dense_pipe(x0, w):
    """Double-buffered: prefetch next layer while computing current."""
    wq, wk, wv = w
    x = x0
    s = torch.cuda.Stream()
    cur = [wq[0].to(DEV, non_blocking=True), wk[0].to(DEV, non_blocking=True),
           wv[0].to(DEV, non_blocking=True)]
    for l in range(LAYERS):
        if l + 1 < LAYERS:
            with torch.cuda.stream(s):
                nxt = [wq[l + 1].to(DEV, non_blocking=True),
                       wk[l + 1].to(DEV, non_blocking=True),
                       wv[l + 1].to(DEV, non_blocking=True)]
                ev = torch.cuda.Event()
                ev.record(s)
        h = F.silu(F.linear(x, cur[0])) * F.linear(x, cur[1])
        x = torch.addmv(x, cur[2].t(), h)
        if l + 1 < LAYERS:
            torch.cuda.current_stream().wait_event(ev)
            cur = nxt
    return x


def batched(x0, w, blocks):
    """Gather fired blocks in host RAM (cheap memcpy), one H2D per matrix."""
    wq, wk, wv = w
    x = x0
    s = torch.cuda.Stream()
    idx = torch.empty(0, dtype=torch.long)

    def stage(l, ib):
        gi = torch.cat([torch.arange(b * BLOCK, (b + 1) * BLOCK) for b in ib])
        return (wq[l].index_select(0, gi).to(DEV, non_blocking=True),
                wk[l].index_select(0, gi).to(DEV, non_blocking=True),
                wv[l].index_select(0, gi).to(DEV, non_blocking=True))

    cur = stage(0, blocks[0])
    ev = None
    for l in range(LAYERS):
        if l + 1 < LAYERS:
            with torch.cuda.stream(s):
                nxt = stage(l + 1, blocks[l + 1])
                ev = torch.cuda.Event()
                ev.record(s)
        dq, dk, dv = cur
        # batched GEMV across fired blocks: [k*128, dim] @ x -> [k*128]
        g = F.silu(torch.mv(dq, x))
        h = g * torch.mv(dk, x)
        x = torch.addmv(x, dv.t(), h)
        if l + 1 < LAYERS:
            torch.cuda.current_stream().wait_event(ev)
            cur = nxt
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
    gb_tok = 3 * LAYERS * HID * DIM * 4 / 2**30
    w = make_stack()
    x0 = torch.randn(DIM, device=DEV) * 0.1
    out = {"block": BLOCK, "layers": LAYERS, "tokens": TOKENS,
           "gb_per_tok_dense": round(gb_tok, 3)}
    ms = measure(lambda xx: dense_pipe(xx, w), x0)
    out["dense_pipe_ms"] = round(ms, 1)
    out["dense_pipe_stream_gbps"] = round(gb_tok / (ms / 1e3), 1)
    for mode, rho in RHO.items():
        blocks = fired_map(rho)
        m2 = measure(lambda xx: batched(xx, w, blocks), x0)
        out[mode + "_ms"] = round(m2, 1)
        out[mode + "_vs_dense_x"] = round(ms / m2, 3)
        out[mode + "_realize"] = round((ms / m2) / (1 / rho), 3)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    os.makedirs("runs/weu_offload_bench", exist_ok=True)
    json.dump(out, open("runs/weu_offload_bench/summary_v2.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
