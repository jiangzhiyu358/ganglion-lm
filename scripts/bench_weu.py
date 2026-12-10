"""WEU v3 GPU accounting: real skip fraction, train/eval latency vs dense reference.

Usage: python scripts/bench_weu.py [--dim 512] [--block 64] [--seq 512] [--steps 40]
Prints per-batch rows: dense/fire eval-forward ms, dense/fire train-step ms,
observed firing rate, realized GEMM-row discount, and the launch-bound diagnosis.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.weu import WeightEmissionUnit  # noqa: E402


def make_pair(dim, block, dev):
    torch.manual_seed(0)
    dense = WeightEmissionUnit(dim, block=block, mode="dense").to(dev)
    fire = WeightEmissionUnit(dim, block=block, mode="fire",
                              rho_target=0.5, rho_warm=2, rho_anneal=8,
                              ctrl_every=5, eps_explore=0.0).to(dev)
    return dense, fire


def bench_eval(net, x, steps):
    net.eval()
    with torch.no_grad():
        for _ in range(3):
            net(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            net(x)
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / steps * 1000


def bench_train(net, x, steps):
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        y = net(x)
        loss = y.pow(2).mean() + (net.last_aux if net.last_aux is not None else 0.0)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        y = net(x)
        loss = y.pow(2).mean() + (net.last_aux if net.last_aux is not None else 0.0)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / steps * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batches", default="4,16,64")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "cuda required for a throughput conclusion"
    free, total = torch.cuda.mem_get_info()
    print(f"gpu free {free/2**20:.0f} MB / {total/2**20:.0f} MB; "
          f"dim={args.dim} block={args.block} L={args.seq}")
    print(f"{'B':>4} {'dense_eval':>10} {'fire_eval':>10} {'dense_step':>10} {'fire_step':>10} "
          f"{'rho':>6} {'gemm_disc':>9}  notes")
    for B in [int(v) for v in args.batches.split(",")]:
        dense, fire = make_pair(args.dim, args.block, "cuda")
        x = torch.randn(B, args.seq, args.dim, device="cuda")
        # train first so the Delta controller settles, then measure both phases
        ds = bench_train(dense, x, args.steps)
        fs = bench_train(fire, x, args.steps)
        de = bench_eval(dense, x, args.steps)
        fe = bench_eval(fire, x, args.steps)
        rho = fire.last.get("fire_mean", float("nan"))
        ds2 = bench_train(dense, x, args.steps)
        fs2 = bench_train(fire, x, args.steps)
        # realized discount on the main matmul: fired rows / all rows
        disc = rho + args.block / args.dim
        print(f"{B:>4} {de:>9.2f}m {fe:>9.2f}m {ds:>9.2f}m {fs:>9.2f}m {rho:>6.3f} {disc:>8.3f}  "
              f"eval x{de/fe:4.2f} step x{ds/fs:4.2f} (settled step x{ds2/fs2:4.2f})")
        del dense, fire, x
        torch.cuda.empty_cache()
    print("peak alloc this run:", round(torch.cuda.max_memory_allocated() / 2**20, 1), "MB")


if __name__ == "__main__":
    main()
