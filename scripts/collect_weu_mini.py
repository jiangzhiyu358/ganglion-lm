"""Aggregate the 3-arm WEU mini A/B into a comparison table + firing-rate curve."""
import json
import os
import sys

ARMS = {"dense": "w_a_dense_cpu", "v2post": "w_b_post_cpu", "v3fire": "w_c_fire_cpu"}
ROOT = os.path.join(os.path.dirname(__file__), "..", "runs", "weu_mini")

rows = []
for label, arm in ARMS.items():
    rp = os.path.join(ROOT, arm, "report.json")
    mp = os.path.join(ROOT, arm, "metrics.jsonl")
    if not os.path.exists(rp):
        rows.append((label, None, "RUNNING/MISSING"))
        continue
    rep = json.load(open(rp, encoding="utf-8"))
    logs = [json.loads(l) for l in open(mp, encoding="utf-8")]
    fire = [l.get("weu_fire_mean") for l in logs if l.get("weu_fire_mean") is not None]
    delta = [l.get("weu_delta_mean") for l in logs if l.get("weu_delta_mean") is not None]
    rows.append((label, rep, (fire, delta)))

print(f"{'arm':8} {'val_loss':>9} {'val_ppl':>8} {'params(M)':>10} {'peak_mem':>9}  probes")
for label, rep, extra in rows:
    if rep is None:
        print(f"{label:8} {extra}")
        continue
    pr = " ".join(f"{k}={v:.2f}" for k, v in rep.get("probes", {}).items())
    print(f"{label:8} {rep['val_loss']:9.4f} {rep['val_ppl']:8.2f} "
          f"{rep['params']['counts']['total']/1e6:10.2f} {rep['peak_mem_mb']:9.1f}  {pr}")
    fire, delta = extra
    if fire:
        n = len(fire)
        pts = [round(fire[min(n-1, int(i*(n-1)/7))], 3) for i in range(8)]
        print(f"{'':8} fire_mean curve: {pts}  (target rho*={0.5})")
    if delta:
        print(f"{'':8} delta curve:     {[round(d,3) for d in delta[::max(1,len(delta)//8)]][:8]}")
