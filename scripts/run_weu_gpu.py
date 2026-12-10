"""WEU 三方对照 GPU run: dense / v2-post / v3-fire, same seed & budget.

镜像 run_weu_mini.py，只是换用 configs/weu/w_{a,b,c}*.yaml（dim384/6L/500steps）
并写入 runs/weu_gpu/。顺序跑三臂，保证同卡同时况可比。"""
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.trainer import train  # noqa: E402

ARMS = ["w_a_dense", "w_b_post", "w_c_fire"]

if __name__ == "__main__":
    for arm in ARMS:
        cfg = yaml.safe_load(open(f"configs/weu/{arm}.yaml", encoding="utf-8"))
        t0 = time.time()
        print(f"===== {arm} start {time.strftime('%H:%M:%S')}", flush=True)
        r = train(cfg, f"runs/weu_gpu/{arm}")
        print(f"===== {arm} done {round(time.time()-t0,1)}s val_loss={r['val_loss']:.4f} "
              f"val_ppl={r['val_ppl']:.2f} probes={r['probes']}", flush=True)
    print("ALL DONE", flush=True)
