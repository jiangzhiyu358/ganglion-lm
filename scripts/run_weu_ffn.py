"""FFN-emission arms (doc 10.14 lever a): f_f1 = mixer dense + FFN fire,
f_f2 = mixer fire + FFN fire. Same seed/budget as the w_* family."""
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.trainer import train  # noqa: E402

ARMS = ["f_f1", "f_f2"]

if __name__ == "__main__":
    for arm in ARMS:
        cfg = yaml.safe_load(open(f"configs/weu/{arm}.yaml", encoding="utf-8"))
        t0 = time.time()
        print(f"===== {arm} start {time.strftime('%H:%M:%S')}", flush=True)
        r = train(cfg, f"runs/weu_ffn/{arm}")
        print(f"===== {arm} done {round(time.time()-t0,1)}s val_loss={r['val_loss']:.4f} "
              f"val_ppl={r['val_ppl']:.2f} probes={r['probes']}", flush=True)
    print("ALL DONE", flush=True)
