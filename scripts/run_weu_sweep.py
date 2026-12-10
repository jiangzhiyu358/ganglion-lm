"""rho_ffn sweep (f_r60/f_r70, 500 steps) + 2000-step long-run arms
(k_a_dense/k_f1/k_f2). Same seed, same per-step budget as the w_*/f_* family;
2k arms scale warmup proportionally (50 -> 200), curriculum constants stay
absolute so they complete inside the longer budget."""
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.trainer import train  # noqa: E402

ARMS = ["z_a_dense", "z_f50", "z_f40", "z_f35"]

if __name__ == "__main__":
    sel = sys.argv[1:] or ARMS
    for arm in sel:
        cfg = yaml.safe_load(open(f"configs/weu/{arm}.yaml", encoding="utf-8"))
        t0 = time.time()
        print(f"===== {arm} start {time.strftime('%H:%M:%S')}", flush=True)
        out = f"runs/weu_zh/{arm}" if arm.startswith("z_") else f"runs/weu_sweep/{arm}"
        r = train(cfg, out)
        print(f"===== {arm} done {round(time.time()-t0,1)}s val_loss={r['val_loss']:.4f} "
              f"val_ppl={r['val_ppl']:.4f} probes={r['probes']}", flush=True)
    print("ALL DONE", flush=True)
