"""Cross-check the weu native kernels against a torch reference.

A: fp32 dense          -> exact vs torch SwiGLU
B: int4 dense          -> exact vs torch on the DEQUANTIZED weights
C: int4 fired rho=0.5  -> equals torch restricted to fired blocks (skipped
                          blocks contribute exactly zero, not "small")
D: scalar vs AVX2 DLL  -> same answer
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
from weu import WeuFFN, load_native  # noqa: E402


def ref(qn, kn, vn, x):
    """torch reference on fp32 (or dequantized) weight matrices."""
    g = torch.nn.functional.silu(x @ qn.T)
    h = g * (x @ kn.T)
    return (x + h @ vn).numpy()


def quantize(w):
    mx = np.abs(w).max(axis=1, keepdims=True)
    s = (mx / 7.0 + 1e-8).astype(np.float32)
    q = np.clip(np.rint(w / s) + 8, 0, 15).astype(np.uint8)
    p = q[:, 0::2] | (q[:, 1::2] << 4)
    return p, s[:, 0]


def dequantize(p, s):
    nib = np.stack([p & 15, p >> 4], axis=2).reshape(p.shape[0], -1)
    return ((nib.astype(np.float32) - 8) * s[:, None])


def main():
    np.random.seed(7)
    torch.manual_seed(7)
    dim, nh, block = 512, 2048, 128
    q = (np.random.randn(nh, dim) * 0.02).astype(np.float32)
    k = (np.random.randn(nh, dim) * 0.02).astype(np.float32)
    v = (np.random.randn(nh, dim) * 0.02).astype(np.float32)
    x = (np.random.randn(dim) * 0.1).astype(np.float32)
    xt = torch.from_numpy(x)
    ok = True

    # A: fp32 dense
    ff32 = WeuFFN(dim, nh, block, "f32", threads=8, q=q, k=k, v=v)
    rA = ref(torch.from_numpy(q), torch.from_numpy(k), torch.from_numpy(v), xt)
    eA = np.abs(ff32(x) - rA).max() / np.abs(rA).max()
    print(f"A f32 dense      rel_max_err={eA:.2e}  {'OK' if eA < 1e-5 else 'FAIL'}")
    ok &= eA < 1e-5

    # int4 pack (numpy side mirrors weu_quantize_i4)
    q4, sq = quantize(q)
    k4, sk = quantize(k)
    v4, sv = quantize(v)
    qn = torch.from_numpy(dequantize(q4, sq))
    kn = torch.from_numpy(dequantize(k4, sk))
    vn = torch.from_numpy(dequantize(v4, sv))

    # B: i4 dense vs dequantized torch
    ffi = WeuFFN(dim, nh, block, "i4", threads=8,
                 q4=q4, k4=k4, v4=v4, sq=sq, sk=sk, sv=sv)
    rB = ref(qn, kn, vn, xt)
    eB = np.abs(ffi(x) - rB).max() / np.abs(rB).max()
    dq = float((torch.from_numpy(q) - qn).abs().max() / torch.from_numpy(q).abs().max())
    print(f"B i4 dense       rel_max_err={eB:.2e} (vs dequantized torch)  quant_rel_dev={dq:.3f}  "
          f"{'OK' if eB < 2e-5 else 'FAIL'}")
    ok &= eB < 2e-5

    # C: i4 with half the blocks fired
    nb = nh // block
    fired = np.zeros(nb, dtype=np.uint8)
    fired[np.random.permutation(nb)[: nb // 2]] = 1
    mask = np.repeat(fired.astype(bool), block)
    rC = ref(qn[mask], kn[mask], vn[mask], xt)
    yC = ffi(x, fired=fired)
    eC = np.abs(yC - rC).max() / np.abs(rC).max()
    print(f"C i4 rho=0.5     rel_max_err={eC:.2e}  {'OK' if eC < 2e-5 else 'FAIL'}")
    ok &= eC < 2e-5

    # D: scalar DLL vs AVX2 DLL
    try:
        lib_s = load_native(prefer_avx2=False)
        ffs = WeuFFN(dim, nh, block, "i4", threads=8, lib=lib_s,
                     q4=q4, k4=k4, v4=v4, sq=sq, sk=sk, sv=sv)
        eD = np.abs(ffs(x, fired=fired) - yC).max() / np.abs(yC).max()
        print(f"D scalar-vs-avx2 rel_max_err={eD:.2e}  {'OK' if eD < 1e-6 else 'FAIL'}")
        ok &= eD < 1e-6
    except FileNotFoundError:
        print("D skipped (only one backend DLL present)")

    print("ALL OK" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
