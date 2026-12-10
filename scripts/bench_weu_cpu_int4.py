"""CPU decode bench, int4-quantized weights: where does the bottleneck move?

fp32 verdict (10.21): bandwidth-bound, emission converts bytes -> ms at 78-85%.
Open question: after int4 (4x fewer bytes), does compute start racing memory,
and does the operator still pay off?

Arms per size (B=1 GEMV decode, block=128 rows, skipped blocks untouched):
  int4_dense : unpack + mv ALL blocks            (quant, no emission)
  int4_s50/35: unpack + mv only fired blocks     (the operator, int4 path)
  f32_s50/35 : fired-block mv on pre-unpacked fp32 weights
               -> upper bound with unpack tax zeroed; gap vs int4 arms is the
                  per-block unpack algorithm cost, NOT memory traffic
  f32_lin    : F.linear fp32 dense baseline (reference from 10.21 rerun)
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
    "M_0.55B": dict(dim=2048, hidden=5632, layers=16),
    "L_1.11B": dict(dim=2048, hidden=5632, layers=32),
}
BLOCK = 128
TOKENS = 48


def quant_block(w):
    # w: [rows, dim] fp32 -> packed uint8 [rows, dim/2], scale [rows]
    s = w.abs().amax(dim=1, keepdim=True) / 7.0 + 1e-8
    q = ((w / s) + 8).round().clamp(0, 15).to(torch.uint8)
    lo, hi = q[:, 0::2], q[:, 1::2]
    packed = lo | (hi << 4)
    return packed, s.squeeze(1)


def make_stack(cfg, seed=0):
    g = torch.Generator().manual_seed(seed)
    dim, hid, L = cfg["dim"], cfg["hidden"], cfg["layers"]
    layers = []
    for _ in range(L):
        row = []
        for shape in ((hid, dim), (hid, dim), (hid, dim)):
            w = torch.randn(*shape, generator=g) * 0.02
            packed, s = quant_block(w)
            row.append((packed, s, w))
        layers.append(row)
    return layers


def unpack_block(packed, dim):
    lo = (packed & 0xF).to(torch.float32) - 8.0
    hi = (packed >> 4).to(torch.float32) - 8.0
    return torch.stack([lo, hi], dim=-1).reshape(packed.shape[0], dim)


def run_layer(layer, dim, x, blocks):
    (pq, sq, fq), (pk, sk, fk), (pv, sv, fv) = layer
    n = len(blocks)
    y = torch.zeros_like(x)
    for b in blocks:
        s = slice(b * BLOCK, (b + 1) * BLOCK)
        g = F.silu(torch.mv(unpack_block(pq[s], dim), x) * sq[s])
        h = g * torch.mv(unpack_block(pk[s], dim), x) * sk[s]
        y += torch.mv(unpack_block(pv[s], dim).t(), h * sv[s])
    return y


def run_layer_f32(layer, x, blocks):
    (_, _, fq), (_, _, fk), (_, _, fv) = layer
    y = torch.zeros_like(x)
    for b in blocks:
        s = slice(b * BLOCK, (b + 1) * BLOCK)
        g = F.silu(torch.mv(fq[s], x))
        h = g * torch.mv(fk[s], x)
        y += torch.mv(fv[s].t(), h)
    return y


def bench(layers, mode, x0, fired):
    x = x0
    dim = x0.shape[0]
    for l, layer in enumerate(layers):
        if mode == "f32_lin":
            fq, fk, fv = layer[0][2], layer[1][2], layer[2][2]
            g = F.silu(F.linear(x, fq))
            h = g * F.linear(x, fk)
            x = x + F.linear(h, fv.t())
        elif mode.startswith("f32_s"):
            x = x + run_layer_f32(layer, x, fired[l])
        else:
            blocks = (list(range(layer[0][0].shape[0] // BLOCK))
                      if mode == "int4_dense" else fired[l])
            x = x + run_layer(layer, dim, x, blocks)
    return x


def measure(layers, x0, mode, fired):
    for _ in range(3):
        bench(layers, mode, x0, fired)
    ts = []
    for _ in range(TOKENS):
        t0 = time.perf_counter()
        bench(layers, mode, x0, fired)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2] * 1e3


def main():
    out = {"threads": THREADS, "block": BLOCK, "tokens": TOKENS}
    res = []
    for name, cfg in SIZES.items():
        layers = make_stack(cfg)
        dim = cfg["dim"]
        x0 = torch.randn(dim) * 0.1
        rng = torch.Generator().manual_seed(7)
        Bn = cfg["hidden"] // BLOCK
        fired = {}
        for rho in (0.5, 0.35):
            k = int(round(Bn * rho))
            fired[rho] = [sorted(torch.randperm(Bn, generator=rng)[:k].tolist())
                          for _ in range(cfg["layers"])]
        gb4 = 3 * cfg["hidden"] * dim * 0.5 * cfg["layers"] / 2**30  # int4 bytes
        row = {"size": name, "gb_per_tok_int4": round(gb4, 3)}
        row["f32_lin_ms"] = round(measure(layers, x0, "f32_lin", None), 2)
        row["int4_dense_ms"] = round(measure(layers, x0, "int4_dense", None), 2)
        base = row["int4_dense_ms"]
        for rho, tag in ((0.5, "s50"), (0.35, "s35")):
            m4 = measure(layers, x0, "int4_" + tag, fired[rho])
            mf = measure(layers, x0, "f32_" + tag, fired[rho])
            row[f"int4_{tag}_ms"] = round(m4, 2)
            row[f"int4_{tag}_vs_dense_x"] = round(base / m4, 3)
            row[f"int4_{tag}_realize"] = round((base / m4) / (1 / rho), 3)
            row[f"f32_{tag}_ms"] = round(mf, 2)
            row[f"int4_{tag}_stream_gbps"] = round(gb4 * rho / (m4 / 1e3), 1)
            row[f"int4_{tag}_vs_f32skip"] = round(mf / m4, 3)
        row["int4_dense_stream_gbps"] = round(gb4 / (base / 1e3), 1)
        row["f32lin_vs_int4dense"] = round(row["f32_lin_ms"] / base, 3)
        res.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del layers
    out["rows"] = res
    os.makedirs("runs/weu_cpu_bench", exist_ok=True)
    with open("runs/weu_cpu_bench/summary_int4.json", "w") as f:
        json.dump(out, f, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
