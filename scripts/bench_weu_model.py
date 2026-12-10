"""Full-model inference throughput: dense vs fire (delta_rel), trained ckpts.

10.11 遗留复测: 单模块 B=64 eval 的 fire 反超 (x1.11) 在整模型上是否成立。
方法: 载入 ckpt.pt (含 delta/s_ema 等 buffer), model.eval + bf16 autocast + no_grad,
真实 token 输入, B 扫描; 记录 ms/forward, tok/s, 峰值显存与 fire 臂实测发射率。
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.model import build_model  # noqa: E402
from ganglion.data import make_split, Batcher  # noqa: E402

SEQ = 256
PAIRS = [
    ("dim768", "runs/weu_scale/s_a_dense/ckpt.pt", "runs/weu_scale/s_c_fire/ckpt.pt"),
    ("dim384", "runs/weu_gpu/w_a_dense/ckpt.pt", "runs/weu_gpu/w_d_rel/ckpt.pt"),
    # 部署口径 (eps_explore=0) 复测臂
    ("dim768x", "runs/weu_scale/s_a_dense/ckpt.pt", "runs/weu_gpu3/s_c_firex/ckpt.pt"),
    ("dim384x", "runs/weu_gpu/w_a_dense/ckpt.pt", "runs/weu_gpu2/w_g_noexp/ckpt.pt"),
]
BS = [1, 8, 16, 32, 64]


def load_arm(path, dev):
    ck = torch.load(path, map_location=dev)
    meta = json.load(open(ck["cfg"]["bin_prefix"] + ".meta.json"))
    mcfg = dict(ck["cfg"]["model"])
    mcfg.setdefault("vocab", meta["vocab"])
    model = build_model(mcfg).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, mcfg["vocab"], ck["cfg"]["bin_prefix"]


def bench_one(model, x, dev, iters=30, warm=8):
    B = x.shape[0]
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(warm):
            model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1e3
    fm = [w.get("fire_mean") for w in model.metrics().get("weu") or []]
    fm = [v for v in fm if v is not None]
    return {"ms": ms, "tps": B * SEQ / (ms / 1e3),
            "peak_mb": torch.cuda.max_memory_allocated() / 2**20,
            "fire": sum(fm) / len(fm) if fm else None}


def main():
    dev = "cuda"
    rows = []
    for tag, dense_pt, fire_pt in PAIRS:
        dm, vocab, binp = load_arm(dense_pt, dev)
        fm, _, _ = load_arm(fire_pt, dev)
        # real validation stream: the firing pattern must reflect trained activations
        _, val_data = make_split(binp)
        for B in BS:
            try:
                vb = Batcher(val_data, SEQ, B, seed=999)
                xb = torch.from_numpy(vb.next()[0]).to(dev)
                a = bench_one(dm, xb, dev)
            except torch.cuda.OutOfMemoryError:
                a = {"ms": None, "tps": None, "peak_mb": None, "fire": None}
            try:
                b = bench_one(fm, xb, dev)
            except torch.cuda.OutOfMemoryError:
                b = {"ms": None, "tps": None, "peak_mb": None, "fire": None}
            ratio = (b["tps"] / a["tps"]) if (a["tps"] and b["tps"]) else None
            rows.append({"pair": tag, "B": B, "dense": a, "fire": b, "ratio": ratio})
            print(f"{tag} B={B:3d} dense {('%7.2fms' % a['ms']) if a['ms'] else '    OOM '}"
                  f" fire {('%7.2fms' % b['ms']) if b['ms'] else '    OOM '}"
                  f"  x{ratio:.2f}  fire_rho={b['fire'] if b['fire'] is None else round(b['fire'],3)}",
                  flush=True)
            del a, b
            torch.cuda.empty_cache()
        del dm, fm
        torch.cuda.empty_cache()
    out = "runs/weu_model_bench"
    os.makedirs(out, exist_ok=True)
    json.dump(rows, open(f"{out}/summary.json", "w"), indent=1)
    print("saved", f"{out}/summary.json")


if __name__ == "__main__":
    main()
