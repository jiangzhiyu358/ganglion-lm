"""WeuSwiGLU (doc 10.14 lever a) correctness battery.

CPU parity/physics + GPU fused-kernel parity. Style mirrors test_weu_v3.py.
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.model import build_model  # noqa: E402
from ganglion.weu import WeuSwiGLU  # noqa: E402

PASS = FAIL = 0


def ck(cond, name, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name} {extra}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {extra}")


def make(dim=96, block=32, dev="cpu", **kw):
    torch.manual_seed(3)
    m = WeuSwiGLU(dim, block=block, **kw).to(dev).eval()
    with torch.no_grad():   # freeze the relative quantum -> step-vs-full parity
        m.s_ema.fill_(0.5)
        m.lam_logit.uniform_(-1.0, 0.5)
        m.delta.uniform_(0.5, 1.5)
        m.route.weight.normal_(0, 0.9)
        m.route.bias.normal_(0, 0.3)
    m._fwd_i = 5000         # beta == beta1
    return m


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B, L, D, blk = 2, 48, 96, 32
    x = torch.randn(B, L, D)

    # t1: held-membrane single-step decode == full-sequence forward, block-emit
    # path == dense-gated path (same math, different reduction order)
    m = make(dev="cpu")
    with torch.no_grad():
        full = m(x)
        st = {"v": None}
        steps = torch.cat([m._fire(x[:, t:t + 1], state=st) for t in range(L)], 1)
    d = (full - steps).abs().max().item()
    ck(d < 2e-4, "parity full-vs-emit", f"maxdiff={d:.2e}")

    # t2: emission runs sparse at high quantum (nfired < B*Bn)
    m2 = make(dev="cpu")
    with torch.no_grad():
        m2.delta.fill_(6.0)
        st2 = {"v": None}
        m2._fire(x[:, :1], state=st2)
        nf = int(st2["nfired"])
        m2._fire(x[:, :1], state=st2)
        nf2 = int(st2["nfired"])
    ck(nf <= 2 * m2.Bn and nf2 <= 2 * m2.Bn, "sparse emission runs",
       f"nfired={nf},{nf2} cap={2 * m2.Bn}")

    # t3: controller pins rho on a stationary stream (train mode, CPU loop path)
    m3 = make(dev="cpu", rho_target=0.4)
    m3.train()
    torch.manual_seed(11)
    xs = torch.randn(2, 64, D)
    for _ in range(400):
        y = m3(xs)
        loss = m3.last_aux
        (0.0 * y.sum() + (loss if torch.is_tensor(loss) else 0.0)).backward()
        m3.zero_grad(set_to_none=True)
    fm = m3.last["fire_mean"]
    ck(0.28 <= fm <= 0.52, "controller pins rho~0.4",
       f"fire={fm:.3f} delta={m3.delta.mean():.3f}")

    # t4: grads reach every learnable part (STE + route + membrane)
    m4 = make(dev="cpu")
    m4.train()
    m4.zero_grad(set_to_none=True)
    y = m4(x[:, :16])
    y.square().mean().backward()
    gsum = {n: (p.grad.abs().sum().item() if p.grad is not None else -1)
            for n, p in m4.named_parameters()}
    ok = all(gsum[k] > 0 for k in ["route.weight", "lam_logit", "alpha",
                                   "gate.weight", "down.weight"])
    ck(ok, "grad flow", {k: round(v, 4) for k, v in gsum.items()})

    # t5: model-level wiring: headmix + ffn_kind=weu trains (fwd/bwd) on CPU
    cfg = dict(variant="headmix", dim=96, layers=2, head_dim=32, heads=3, kv_heads=1,
               ffn_mult=4, ffn_kind="weu",
               weu_ffn=dict(block=32, rho_target=0.5),
               fusion="gated",
               recipes={"w": [["gqa", {"head_dim": 32, "heads": 3, "kv_heads": 1, "window": None}],
                               ["weu", {"block": 32, "mode": "fire"}]]},
               experts=["w"])
    mdl = build_model(cfg)
    tok = torch.randint(0, 141, (2, 40))
    logits, loss = mdl(tok, targets=tok)
    (loss + mdl.weu_aux * 0.01).backward()
    kinds = sorted({type(b.ffn).__name__ for b in mdl.blocks})
    nweu = sum(1 for mm in mdl.modules() if isinstance(mm, WeuSwiGLU))
    ck(kinds == ["WeuSwiGLU"] and nweu == 2 and torch.isfinite(loss),
       "model wiring fwd/bwd", f"loss={loss.item():.3f} ffn_weu={nweu}")

    # t6: GPU fused-kernel path parity vs eager loop (the training fast path)
    if dev == "cuda":
        mg = make(dev="cuda")
        xg = x.to("cuda")
        with torch.no_grad():
            yg = mg(xg)                      # triton fused membrane
            mg._triton_broken = True
            ye = mg(xg)                      # forced eager loop
        ck(torch.allclose(yg, ye, atol=2e-4, rtol=0), "gpu fused-vs-loop",
           f"maxdiff={(yg - ye).abs().max().item():.2e}")
        mh = make(dev="cuda")
        with torch.no_grad():
            hf = mh(xg)
            stg = {"v": None}
            hs = torch.cat([mh._fire(xg[:, t:t + 1], state=stg) for t in range(L)], 1)
        # fp32 tl.dot runs tf32 -> abs err ~1e-3 expected; production is bf16
        rel6 = (hf - hs).abs().max().item() / max(hf.abs().max().item(), 1e-6)
        ck(rel6 < 5e-3, "gpu state-emit parity", f"rel={rel6:.2e}")

        # t7: triton grouped-emit kernel vs the same state path on CPU math
        # (host-loop fallback), fp32 and bf16
        mk = make(dev="cuda")
        with torch.no_grad():
            kf = mk(xg)
            st1 = {"v": None}
            y1 = torch.cat([mk._fire(xg[:, t:t + 1], state=st1) for t in range(L)], 1)
            mk2 = make(dev="cuda")
            mk2.load_state_dict(mk.state_dict())
            mk2._triton_broken = True          # force host-loop emit fallback
            st2 = {"v": None}
            y2 = torch.cat([mk2._fire(xg[:, t:t + 1], state=st2) for t in range(L)], 1)
        d12 = (y1 - y2).abs().max().item()
        scale = kf.abs().max().item()
        ck(d12 < 5e-3 * max(scale, 1.0), "gpu kernel-vs-host emit",
           f"maxdiff={d12:.2e} scale={scale:.2f}")
        # bf16: same-trajectory kernel vs host-loop. NOTE (doc 10.15): bf16
        # vs the fp32 dense reference can FLIP near-threshold discrete fires
        # (~1 block of output diff) - that is the event nature, not a bug.
        xgb = xg.to(torch.bfloat16)
        mb = make(dev="cuda")
        for n in ["gate", "up", "down", "route"]:
            getattr(mb, n).weight.data = getattr(mb, n).weight.data.bfloat16()
            if getattr(mb, n).bias is not None:
                getattr(mb, n).bias.data = getattr(mb, n).bias.data.bfloat16()
        mh2 = make(dev="cuda")
        for n in ["gate", "up", "down", "route"]:   # same deterministic init, same bf16 view
            getattr(mh2, n).weight.data = getattr(mh2, n).weight.data.bfloat16()
            if getattr(mh2, n).bias is not None:
                getattr(mh2, n).bias.data = getattr(mh2, n).bias.data.bfloat16()
        mh2._triton_broken = True
        with torch.no_grad():
            stb = {"v": None}
            bs = torch.cat([mb._fire(xgb[:, t:t + 1], state=stb) for t in range(L)], 1)
            sth = {"v": None}
            bh = torch.cat([mh2._fire(xgb[:, t:t + 1], state=sth) for t in range(L)], 1)
        rel = (bs - bh).abs().max().item() / max(bs.abs().max().item(), 1e-6)
        ck(rel < 0.05, "gpu bf16 kernel-vs-host same-trajectory", f"rel={rel:.3e}")

    print(f"TOTAL pass={PASS} fail={FAIL}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
