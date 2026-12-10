"""End-to-end GPU smoke: real config w_c_fire (dim384/6L) for 12 steps."""
import os, sys, time
import yaml
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.trainer import train

cfg = yaml.safe_load(open("configs/weu/w_c_fire.yaml", encoding="utf-8"))
cfg["steps"] = 12
cfg["warmup"] = 4
cfg["log_every"] = 4
cfg["eval_batches"] = 2
cfg["probe_pairs"] = 2
t0 = time.time()
r = train(cfg, "runs/weu_mini/smoke_gpu")
print(f"SMOKE OK {time.time()-t0:.0f}s val_loss={r['val_loss']:.4f} val_ppl={r['val_ppl']:.2f}", flush=True)
