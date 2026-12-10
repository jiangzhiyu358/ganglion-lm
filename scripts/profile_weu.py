"""WEU fire-mode cost attribution: membrane loop vs gather block-GEMM vs syncs."""
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def sync_time(fn, n=30, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


def main():
    B, L, D, G = 16, 512, 512, 64
    Bn = D // G
    dev = "cuda"
    x = torch.randn(B, L, D, device=dev)
    lam = torch.full((Bn,), 0.5, device=dev)
    delta = torch.full((Bn,), 0.6, device=dev)
    route = torch.randn(B, L, Bn, device=dev)

    # 1) membrane loop only (no host syncs): pure elementwise recurrence
    def mem_loop():
        v = torch.zeros(B, Bn, device=dev)
        for t in range(L):
            v = lam * v + route[:, t]
            q = v / delta
            a = q.trunc().clamp(-3, 3)
            v = v - delta * a
        return v

    t_mem = sync_time(mem_loop)

    # 2) same loop but WITHOUT reset branch (lower bound of loop cost)
    def mem_noreset():
        v = torch.zeros(B, Bn, device=dev)
        for t in range(L):
            v = lam * v + route[:, t]
        return v

    t_noreset = sync_time(mem_noreset)

    # 3) gather block-GEMM loop with .any()/.nonzero() syncs (current impl)
    fire = torch.rand(B, L, Bn, device=dev) < 0.5
    w = torch.randn(D, D, device=dev)
    g = torch.rand(B, L, Bn, device=dev)
    y = torch.zeros_like(x)

    def gemm_sync():
        for b in range(Bn):
            sel = fire[:, :, b]
            if not sel.any():            # host sync
                continue
            idx = sel.nonzero()          # host sync
            sl = slice(b * G, (b + 1) * G)
            xs = x[idx[:, 0], idx[:, 1]]
            y[idx[:, 0], idx[:, 1], sl] = g[idx[:, 0], idx[:, 1], b].unsqueeze(-1) * F.silu(xs @ w[:, sl])

    t_gemm_sync = sync_time(gemm_sync)

    # 4) same math, zero syncs: compute all blocks densely, mask via multiply (upper bound
    #    of what a sync-free dispatch could reach per-block; NOT a skipping impl)
    def gemm_dense_all():
        for b in range(Bn):
            sl = slice(b * G, (b + 1) * G)
            y[:, :, sl] = g[:, :, b:b + 1] * F.silu(x @ w[:, sl])

    t_dense_all = sync_time(gemm_dense_all)

    # 5) full dense reference matmul (single kernel, no loop)
    def one_matmul():
        F.silu(x @ w)

    t_one = sync_time(one_matmul)

    print(f"membrane loop (with reset, no syncs): {t_mem:.2f} ms")
    print(f"membrane loop (no reset, floor):      {t_noreset:.2f} ms")
    print(f"gather block-GEMM with syncs:         {t_gemm_sync:.2f} ms")
    print(f"all-block GEMM loop, sync-free:       {t_dense_all:.2f} ms")
    print(f"single fused dense matmul:            {t_one:.2f} ms")
    print("note: timings under co-running GPU job; ratios are the signal")


if __name__ == "__main__":
    main()
