"""int4 + emission-gate CPU bench: after quantization eats 4x of the bytes,
does skipping blocks still convert saved bytes to saved time?

Symmetric to bench_weu_cpu.py (fp32, round 17) on the same stacks:
  fp32_lin     : dense fp32 baseline (re-measured here, same session)
  int4_dense   : per-row affine int4 (2 nibbles/byte), unpack-on-read, all rows
  int4_skip50  : unpack + GEMV only fired blocks (128-row blocks)
  int4_skip35  : rho=0.35
Down weights stored [hidden, dim] row-contiguous so a skipped block's bytes
are never touched. Unpack is vectorized per (layer, matrix), not per block,
which mirrors a llama.cpp-style kernel: the Python-side overhead here is the
tax a C++ port would remove, reported separately from the memory math.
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
RHO = {"int4_skip50": 0.5, "int4_skip35": 0.35}
TOKENS = 32


def quantize_packed(w, g):
    """per-row affine int4 -> packed uint8 [hid, dim/2], scale fp32 [hid]."""
    scale = (w.abs().amax(dim=1, keepdim=True) / 7.0).clamp_min(1e-8)
    q = (w / scale).round().clamp(-7, 7) + 8          # 1..15, 8 == zero
    q = q.to(torch.uint8)
    lo = q[:, 0::2]
    hi = q[:, 1::2]
    packed = lo | (hi << 4)
    return packed.contiguous(), scale.squeeze(1)


def unpack_rows(packed, rows):
    """int4 bytes -> float32 values (offset 8), vectorized strided copy."""
    lo = (packed & 0xF).to(torch.float32)
    hi = (packed >> 4).to(torch.float32)
    qf = torch.empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.float32)
    qf[:, 0::2] = lo
    qf[:, 1::2] = hi
    return (qf - 8.0) if rows is None else qf - 8.0   # offset folded later


def make_stack(cfg, seed=0):
    gg = torch.Generator().manual_seed(seed)
    dim, hid, L = cfg["dim"], cfg["hidden"], cfg["layers"]
    lin, i4 = [], []
    for _ in range(L):
        ws = [torch.randn(hid, dim, generator=gg) * 0.02 for _ in range(3)]
        lin.append(ws)
        row = []
        for w in ws:
            p, s = quantize_packed(w, gg)
            row.append((p, s))
        i4.append(row)
    return lin, i4


def fired_rows(Bn, k, rng, dim):
    idx = torch.randperm(Bn, generator=rng)[:k]
    rows = torch.cat([torch.arange(b * BLOCK, (b + 1) * BLOCK) for b in sorted(idx.tolist())])
    return rows


def token_int4(x0, i4, rows_per_mat):
    """rows_per_mat: None => dense; else [rows_q, rows_k, rows_v]."""
    x = x0
    for l, mats in enumerate(i4):
        for j, (p, s) in enumerate(mats):
            r = None if rows_per_mat is None else rows_per_mat[l][j]
            pk = p if r is None else p.index_select(0, r)
            sc = s if r is None else s.index_select(0, r)
            qf = unpack_rows(pk, r)
            if j < 2:
                out = F.linear(x, qf) * sc if False else torch.mul(F.linear(x, qf), sc)
                if j == 0:
                    g = F.silu(out)
                else:
                    h = g * out
            else:
                x = torch.addmv(x, qf.t(), h * sc)
    return x


def token_fp32(x0, lin):
    x = x0
    for (wq, wk, wv) in lin:
        g = F.silu(F.linear(x, wq))
        h = g * F.linear(x, wk)
        x = torch.addmv(x, wv.t(), h)
    return x


def measure(fn, x0, tokens=TOKENS):
    for _ in range(3):
        fn(x0)
    ts = []
    for _ in range(tokens):
        t0 = time.perf_counter()
        fn(x0)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2] * 1e3


def main():
    out = {"threads": THREADS, "block": BLOCK, "tokens": TOKENS}
    res = []
    for name, cfg in SIZES.items():
        lin, i4 = make_stack(cfg)
        dim = cfg["dim"]
        x0 = torch.randn(dim) * 0.1
        Bn = cfg["hidden"] // BLOCK
        rng = torch.Generator().manual_seed(7)
        rows_all = {}
        for mode, rho in RHO.items():
            k = int(round(Bn * rho))
            rows_all[mode] = [[
                [fired_rows(Bn, k, rng, dim) for _ in range(3)]
                for _ in range(cfg["layers"])]]
        gb_f32 = 3 * cfg["hidden"] * dim * 4 * cfg["layers"] / 2**30
        gb_i4 = 3 * cfg["hidden"] * dim * 0.5 * cfg["layers"] / 2**30
        row = {"size": name, "gb_tok_f32": round(gb_f32, 3),
               "gb_tok_i4": round(gb_i4, 3)}
        row["fp32_lin_ms"] = round(measure(lambda xx: token_fp32(xx, lin), x0), 3)
        row["int4_dense_ms"] = round(measure(
            lambda xx: token_int4(xx, i4, None), x0), 3)
        for mode, rho in RHO.items():
            rp = rows_all[mode]
            ms = measure(lambda xx: token_int4(xx, i4, rp), x0)
            row[mode + "_ms"] = round(ms, 3)
            row[mode + "_vs_int4dense_x"] = round(row["int4_dense_ms"] / ms, 3)
            row[mode + "_vs_fp32dense_x"] = round(row["fp32_lin_ms"] / ms, 3)
            eff = gb_i4 * rho / (ms / 1e3)
            row[mode + "_stream_gbps"] = round(eff, 1)
        row["fp32dense_gbps"] = round(gb_f32 / (row["fp32_lin_ms"] / 1e3), 1)
        row["int4dense_gbps"] = round(gb_i4 / (row["int4_dense_ms"] / 1e3), 1)
        res.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del lin, i4
    out["rows"] = res
    os.makedirs("runs/weu_cpu_bench", exist_ok=True)
    json.dump(out, open("runs/weu_cpu_bench/summary_int4.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
