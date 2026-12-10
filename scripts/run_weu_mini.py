"""WEU 三方对照 mini run (CPU): dense / v2-post / v3-fire, same seed & budget."""
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.trainer import train  # noqa: E402

ARMS = ["w_a_dense_cpu", "w_b_post_cpu", "w_c_fire_cpu"]

if __name__ == "__main__":
    for arm in ARMS:
        cfg = yaml.safe_load(open(f"configs/weu/{arm}.yaml", encoding="utf-8"))
        t0 = time.time()
        print(f"===== {arm} start {time.strftime('%H:%M:%S')}", flush=True)
        r = train(cfg, f"runs/weu_mini/{arm}")
        print(f"===== {arm} done {round(time.time()-t0,1)}s val_loss={r['val_loss']:.4f} "
              f"val_ppl={r['val_ppl']:.2f} probes={r['probes']}", flush=True)
    print("ALL DONE", flush=True)
