"""WEU 量子相对化重跑: 只跑 d 臂 (fire + delta_rel), 与 w_c_fire 同卡况同预算对照."""
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.trainer import train  # noqa: E402

ARM = "w_d_rel"

if __name__ == "__main__":
    cfg = yaml.safe_load(open(f"configs/weu/{ARM}.yaml", encoding="utf-8"))
    t0 = time.time()
    print(f"===== {ARM} start {time.strftime('%H:%M:%S')}", flush=True)
    r = train(cfg, f"runs/weu_gpu/{ARM}")
    print(f"===== {ARM} done {round(time.time()-t0,1)}s val_loss={r['val_loss']:.4f} "
          f"val_ppl={r['val_ppl']:.2f} probes={r['probes']}", flush=True)
