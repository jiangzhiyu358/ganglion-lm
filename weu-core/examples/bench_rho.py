"""One-command demo: decode ms vs firing ratio rho, f32 and int4 kernels.

Usage: python examples/bench_rho.py [--dim 2048 --nh 5632 --nlayers 8]
Prints a table: per rho in {1.0, 0.5, 0.35}: token ms and speedup vs dense.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from weu import WeuFFN  # noqa: E402


def bench(fn, x, fired, reps=20):
    for _ in range(3):
        fn(x, fired)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(x, fired)
        ts.append(time.perf_counter() - t0)
    return sorted(ts)[len(ts) // 2] * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--nh", type=int, default=5632)
    ap.add_argument("--nlayers", type=int, default=8)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    dim, nh, nl, block = args.dim, args.nh, args.nlayers, args.block
    assert nh % block == 0
    nb = nh // block
    rng = np.random.default_rng(0)
    print(f"shape: {nl} layers x SwiGLU(dim={dim}, nh={nh}, block={block}), {args.threads} threads")

    for mode in ("f32", "i4"):
        layers = []
        for _ in range(nl):
            kw = dict(dim=dim, nh=nh, block=block, mode=mode, threads=args.threads)
            if mode == "f32":
                kw.update(q=(rng.standard_normal((nh, dim)) * 0.02).astype(np.float32),
                          k=(rng.standard_normal((nh, dim)) * 0.02).astype(np.float32),
                          v=(rng.standard_normal((nh, dim)) * 0.02).astype(np.float32))
            else:
                from weu import load_native
                lib = load_native()
                q4 = np.zeros((nh, dim // 2), np.uint8)
                k4 = np.zeros((nh, dim // 2), np.uint8)
                v4 = np.zeros((nh, dim // 2), np.uint8)
                sq, sk, sv = (np.zeros(nh, np.float32) for _ in range(3))
                for w, p, s in zip(
                        ((rng.standard_normal((nh, dim)) * 0.02).astype(np.float32) for _ in range(3)),
                        (q4, k4, v4), (sq, sk, sv)):
                    lib.weu_quantize_i4(w.ctypes.data, p.ctypes.data, s.ctypes.data, nh, dim)
                kw.update(q4=q4, k4=k4, v4=v4, sq=sq, sk=sk, sv=sv)
            layers.append(WeuFFN(**kw))

        x = (rng.standard_normal(dim) * 0.1).astype(np.float32)

        def run_all(xx, fired):
            for ff in layers:
                xx = ff(xx, fired=fired)
            return xx

        dense = bench(run_all, x, None)
        print(f"{mode}: dense {dense:.2f} ms/token")
        for rho in (0.5, 0.35):
            fired = np.zeros(nb, dtype=np.uint8)
            fired[rng.permutation(nb)[: int(round(nb * rho))]] = 1
            t = bench(run_all, x, fired)
            print(f"{mode}: rho={rho:.2f} {t:.2f} ms/token  x{dense / t:.2f} vs dense")


if __name__ == "__main__":
    main()
