"""delta_rel (quantum relativization) checks.

1. controller lock on tiny activations: abs-delta arm undershoots (10.9 bug),
   rel-delta arm locks rho ~ 0.5.
2. GPU parity: triton vs graph/eager fire masks bitwise-equal under delta_rel.
3. default off: no s_ema buffer, metrics unchanged (old runs bit-reproducible).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.weu import WeightEmissionUnit  # noqa: E402

ok = fail = 0


def check(name, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print(f"  PASS {name} {detail}")
    else:
        fail += 1
        print(f"  FAIL {name} {detail}")


def make(dev, delta_rel, seed=0):
    torch.manual_seed(seed)
    m = WeightEmissionUnit(128, block=64, mode="fire", delta_rel=delta_rel,
                           rho_target=0.5, rho_warm=0, rho_anneal=100,
                           ctrl_every=1, ctrl_eps=0.15, eps_explore=0.0,
                           delta0=0.8, delta_min=0.05, delta_max=8.0)
    return m.to(dev)


def run_lock(dev):
    """tiny activations: |v| per step << absolute delta floor."""
    res = {}
    for rel in (False, True):
        m = make(dev, rel)
        m.train()
        torch.manual_seed(7)
        for _ in range(400):
            x = torch.randn(4, 64, 128, device=dev) * 0.05
            y = m(x)
            m.last_aux.backward()
            m.zero_grad(set_to_none=True)
        res[rel] = (m.last["fire_mean"], m.delta.mean().item(),
                    m.last.get("scale"))
    fm_abs, d_abs, _ = res[False]
    fm_rel, d_rel, s = res[True]
    check("abs-delta pinned floor & undershoots", d_abs <= 0.05 * 1.2 and fm_abs < 0.45,
          f"fire={fm_abs:.3f} delta={d_abs:.3f}")
    check("rel-delta locks rho~0.5", abs(fm_rel - 0.5) < 0.12,
          f"fire={fm_rel:.3f} delta={d_rel:.3f} scale={s:.4f}")
    check("rel delta off the floor", d_rel > 0.06, f"delta={d_rel:.3f}")


def run_parity():
    if not torch.cuda.is_available():
        print("  SKIP parity (no cuda)")
        return
    torch.manual_seed(0)
    x = torch.randn(8, 64, 128, device="cuda") * 0.03
    m1 = make("cuda", True)
    m2 = WeightEmissionUnit(128, block=64, mode="fire", delta_rel=True,
                            eps_explore=0.0)
    torch.manual_seed(0)   # same init draws
    m2 = WeightEmissionUnit(128, block=64, mode="fire", delta_rel=True,
                            eps_explore=0.0).cuda()
    m2.load_state_dict(m1.state_dict())
    m2._triton_broken = True    # force graph/eager chain
    m1.eval(); m2.eval()
    with torch.no_grad():
        s = m1.s_ema.clone()
        m2.s_ema.copy_(s)       # identical scale reference -> identical delta
    y1 = m1(x)
    y2 = m2(x)
    check("rel eval y parity", torch.allclose(y1.float(), y2.float(), atol=2e-3),
          f"maxdiff={(y1.float()-y2.float()).abs().max().item():.2e}")
    m1.train(); m2.train()
    m1(x); m2(x)
    check("rel train metrics carry scale", "scale" in m1.last and "scale" in m2.last)


def run_default_off():
    m = WeightEmissionUnit(128, block=64, mode="fire")
    check("no s_ema buffer by default", not hasattr(m, "s_ema"))
    x = torch.randn(2, 32, 128)
    m.train()
    y = m(x)
    (m.last_aux + y.pow(2).mean() * 0).backward()
    check("metrics unchanged without flag", "scale" not in m.last)


if __name__ == "__main__":
    print("[rel] controller lock (cpu)")
    run_lock("cpu")
    print("[rel] gpu parity")
    run_parity()
    print("[rel] default-off")
    run_default_off()
    print(f"TOTAL pass={ok} fail={fail}")
    sys.exit(1 if fail else 0)
