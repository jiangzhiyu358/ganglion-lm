"""Single-arm WEU runner: python scripts/run_weu_one.py <arm> [run_dir].

arm 名对应 configs/weu/<arm>.yaml；run_dir 默认 runs/weu_gpu/<arm>。"""
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.trainer import train  # noqa: E402

if __name__ == "__main__":
    arm = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else f"runs/weu_gpu/{arm}"
    cfg = yaml.safe_load(open(f"configs/weu/{arm}.yaml", encoding="utf-8"))
    t0 = time.time()
    print(f"===== {arm} start {time.strftime('%H:%M:%S')}", flush=True)
    r = train(cfg, out)
    print(f"===== {arm} done {round(time.time()-t0,1)}s val_loss={r['val_loss']:.4f} "
          f"val_ppl={r['val_ppl']:.2f} probes={r['probes']}", flush=True)
