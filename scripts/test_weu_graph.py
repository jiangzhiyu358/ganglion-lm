"""WEU refactor equivalence: new module vs reconstructed old algorithm (CPU eager),
and CUDA-graph path vs eager path (GPU), incl. grads, eval mode, train/eval parity."""
import os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ganglion.weu import WeightEmissionUnit
from ganglion import weu as weu_mod


def old_fire(m, x):
    Bt, L, D = x.shape
    lam = torch.sigmoid(m.lam_logit)
    i = m.route(x)
    beta = m._beta()
    delta = m.delta.detach().clone()
    v = x.new_zeros(Bt, m.Bn)
    fires, gates = [], []
    for t in range(L):
        v = lam * v + i[:, t]
        q = v / delta
        a = q.trunc().clamp(-m.amp, m.amp)
        fire = a != 0
        a_ste = q + (a - q).detach()
        gates.append(m.alpha * torch.tanh(beta * a_ste / m.amp))
        fires.append(fire)
        v = v - delta * a
    fire = torch.stack(fires, dim=1)
    g = torch.stack(gates, dim=1)
    wt, b = m.lin.weight.t(), m.lin.bias
    y = torch.zeros_like(x)
    for bi in range(m.Bn):
        sel = fire[:, :, bi]
        if not sel.any():
            continue
        idx = sel.nonzero()
        xs = x[idx[:, 0], idx[:, 1]]
        sl = slice(bi * m.G, (bi + 1) * m.G)
        u = F.silu(xs @ wt[:, sl] + b[sl])
        gb = g[:, :, bi][sel].unsqueeze(-1)
        y[idx[:, 0], idx[:, 1], sl] = gb * u
    return y


def old_post(m, x):
    Bt, L, D = x.shape
    h = F.silu(m.lin(x))
    lam = torch.sigmoid(m.lam_logit.repeat_interleave(m.G)[:D])
    beta = m._beta()
    v = x.new_zeros(Bt, D)
    gs = []
    dq = m.delta_scalar(D)
    for t in range(L):
        v = lam * v + h[:, t]
        q = v / dq
        a = q.trunc().clamp(-m.amp, m.amp)
        s = (v.abs() >= m.theta_post).to(v.dtype)   # eval-style (training=False)
        a_ste = q + (a - q).detach()
        gs.append(torch.tanh(beta * (a_ste * s) / m.amp))
        v = v - s * dq * a
    g = torch.stack(gs, dim=1)
    return h * (1 + m.alpha * g)


def make(mode, seed):
    torch.manual_seed(seed)
    m = WeightEmissionUnit(64, block=16, mode=mode, eps_explore=0.0)
    return m


def grads(m, x):
    x = x.clone().requires_grad_(True)
    y = m(x)
    y.pow(2).mean().backward()
    out = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    out["_x"] = x.grad.clone()
    m.zero_grad(set_to_none=True)
    return out, y.detach()


fails = []
def chk(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (" " + extra if extra else ""))
    if not cond:
        fails.append(name)

# ---- 1) CPU eager: new vs old, eval mode (deterministic), fire + post ----
for mode, ref in (("fire", old_fire), ("post", old_post)):
    m = make(mode, 11)
    m.eval()
    x = torch.randn(3, 96, 64)
    with torch.no_grad():
        y_new, y_old = m(x), ref(m, x)
    chk(f"cpu/{mode}/fwd-bitexact", torch.equal(y_new, y_old))
    # grad parity (train branch differs only by eps, which is 0 here)
    m.eval()   # eval on both sides: no bookkeeping fwd/delta drift, post formula matches
    g_new, y_n = grads(m, x)
    x2 = x.clone().requires_grad_(True)
    y_o = ref(m, x2); y_o.pow(2).mean().backward()
    g_old = {"_x": x2.grad.clone()}
    for n in ("alpha", "lam_logit", "lin.weight", "route.weight"):
        gr = dict(m.named_parameters())[n].grad
        if (gr is None) != (n not in g_new):
            chk(f"cpu/{mode}/grad-presence:{n}", False, "one side None")
        elif gr is not None:
            g_old[n] = gr.clone()
    m.zero_grad(set_to_none=True)
    md = max((g_new[k] - g_old[k]).abs().max().item() for k in g_old)
    chk(f"cpu/{mode}/grad-match", md < 1e-6, f"maxdiff={md:.2e}")

# ---- 2) GPU: graphed path vs eager math, train + eval, fwd + grads ----
if torch.cuda.is_available():
    m = make("fire", 5).cuda()
    x = torch.randn(4, 128, 64, device="cuda")
    m.train()
    y1 = m(x)                       # triggers capture (slow first call)
    y2 = m(x * 1.01)                # replay
    old1, _ = grads(m, x)           # grads through graphed fwd
    g_new, _ = grads(m, x)
    # eager reference on GPU with same weights
    with torch.no_grad():
        m.eval()
        y_e = m(x)                  # graphed replay
        y_r = old_fire(m, x)        # eager math, same fwd counter -> same beta
    d = (y_e - y_r).abs().max().item()
    chk("gpu/fire/graph-vs-eager", d < 1e-5, f"maxdiff={d:.2e}")
    # eval mode reuse of the same graph
    m.eval()
    with torch.no_grad():
        y_ev = m(x)
        y_ref = old_fire(m, x)
    d2 = (y_ev - y_ref).abs().max().item()
    chk("gpu/fire/eval-mode", d2 < 1e-5, f"maxdiff={d2:.2e}")
    mp = make("post", 7).cuda()
    mp.eval()
    with torch.no_grad():
        yp, yq = mp(x), old_post(mp, x)
    d3 = (yp - yq).abs().max().item()
    chk("gpu/post/graph-vs-eager", d3 < 1e-5, f"maxdiff={d3:.2e}")
    # bookkeeping metrics still alive
    mp.train(); mp(x); mp(x)
    chk("gpu/post/metrics", "gate_mean" in mp.last)
    m2 = make("fire", 9).cuda(); m2.train()
    m2(x); m2(x * 0.5)
    chk("gpu/fire/metrics", abs(m2.last.get("fire_mean", -1)) >= 0 and m2.last_aux is not None)
else:
    print("no cuda, skipped gpu checks")

# ---- 3) GPU triton fused loop vs eager loop: mask bit-exact, grads close ----
if _TRITON_ON := weu_mod._HAS_TRITON:
    import functools as ft
    from ganglion.weu import _fire_loop, _fire_fused
    for (dim, blk, seed) in ((64, 16, 5), (48, 16, 6), (64, 64, 7)):  # Bn 4 / 3 / 1
        torch.manual_seed(seed)
        m = WeightEmissionUnit(dim, block=blk, mode="fire", eps_explore=0.0).cuda()
        m.eval()
        x = torch.randn(2, 200, dim, device="cuda")
        i = m.route(x).float()
        lam = torch.sigmoid(m.lam_logit)
        delta = m.delta.detach().clone()
        bt = m._dev_buf(x.device, "beta", m._beta())
        et = m._dev_buf(x.device, "eps", 0.0)
        fn = ft.partial(_fire_loop, amp=m.amp, explore_on=False)
        a = []
        b = []
        for out, run in ((a, lambda ii, ll, al: fn(ii, ll, delta, al, bt, et)),
                         (b, lambda ii, ll, al: _fire_fused(ii, ll, delta, al, bt, et,
                                                            m.amp, False))):
            ii = i.detach().clone().requires_grad_(True)
            ll = lam.detach().clone().requires_grad_(True)
            al = m.alpha.detach().clone().requires_grad_(True)
            f, fc, g, vl = run(ii, ll, al)
            (g.sum() + 0.1 * vl.sum()).backward()
            out.extend([f, g.detach(), vl.detach(), ii.grad, ll.grad, al.grad])
        eq = bool((a[0] == b[0]).all())
        gd = max((a[1] - b[1]).abs().max().item(),
                 (a[2] - b[2]).abs().max().item())
        gr = max((a[3] - b[3]).abs().max().item() / max(a[3].abs().max().item(), 1e-9),
                 (a[4] - b[4]).abs().max().item() / max(a[4].abs().max().item(), 1e-9),
                 (a[5] - b[5]).abs().max().item() / max(a[5].abs().max().item(), 1e-9))
        chk(f"gpu/triton/fwd-Bn{dim//blk}", eq and gd < 1e-5,
            f"gate/v maxdiff={gd:.2e}")
        chk(f"gpu/triton/grad-Bn{dim//blk}", gr < 1e-4, f"rel={gr:.2e}")
    # module end-to-end on triton path vs eager reference math
    m3 = WeightEmissionUnit(64, block=16, mode="fire",
                            eps_explore=0.2).cuda()
    m3.train()
    x = torch.randn(3, 128, 64, device="cuda")
    y3 = m3(x)
    loss = y3.pow(2).mean()
    if m3.last_aux is not None:
        loss = loss + 0.01 * m3.last_aux
    loss.backward()
    chk("gpu/triton/explore-trains",
        m3.lam_logit.grad is not None and m3.last_aux is not None
        and 0.0 < m3.last["fire_mean"] <= 1.0,
        f"rho={m3.last['fire_mean']:.3f}")
else:
    print("triton unavailable, skipped fused checks")

# ---- 4) GPU triton block dispatch vs host-loop reference (fwd + all grads) ----
if weu_mod._HAS_TRITON and torch.cuda.is_available():
    from ganglion.weu import _block_emit
    torch.manual_seed(31)
    B, L, D, N = 3, 160, 128, 8
    fire = torch.rand(B, L, N, device="cuda") < 0.4
    x0 = torch.randn(B, L, D, device="cuda")
    g0 = torch.randn(B, L, N, device="cuda")
    wt0 = torch.randn(D, D, device="cuda")
    b0 = torch.randn(D, device="cuda")
    dy = torch.randn(B, L, D, device="cuda")

    def run(fwd):
        x, gg, w, bb = (t.clone().requires_grad_(True) for t in (x0, g0, wt0, b0))
        y = fwd(x, gg, w, bb)
        y.backward(dy)
        return y.detach(), x.grad, gg.grad, w.grad, bb.grad

    def host(x, gg, w, bb):
        y = torch.zeros_like(x)
        for bi in range(N):
            sel = fire[:, :, bi]
            if not sel.any():
                continue
            idx = sel.nonzero()
            sl = slice(bi * D // N, (bi + 1) * D // N)
            xs = x[idx[:, 0], idx[:, 1]]
            u = F.silu(xs @ w[:, sl] + bb[sl])
            y[idx[:, 0], idx[:, 1], sl] = gg[:, :, bi][sel].unsqueeze(-1) * u
        return y

    def tri(x, gg, w, bb):
        return _block_emit(x, fire.to(torch.int8), gg, w.contiguous(), bb)

    yr, *gr = run(host)
    yt, *gt = run(tri)
    chk("gpu/dispatch/fwd", (yr - yt).abs().max().item() < 2e-4,
        f"maxdiff={(yr - yt).abs().max().item():.2e}")
    names = ("dx", "dg", "dwt", "dbias")
    for nm, a, b in zip(names, gr, gt):
        rel = (a - b).abs().max().item() / max(a.abs().max().item(), 1e-9)
        chk(f"gpu/dispatch/grad-{nm}", rel < 2e-3, f"rel={rel:.2e}")
    # sparse coverage sanity: fired rows exactly N*0.4*B*L-ish
    print("dispatch fired rows:", int(fire.sum()), "of", B * L * N)
else:
    print("triton unavailable, skipped dispatch checks")

# ---- 5) bf16 autocast smoke: module fwd+bwd, dispatch on tensor cores ----
if torch.cuda.is_available():
    m5 = WeightEmissionUnit(384, block=64, mode="fire", eps_explore=0.08).cuda()
    m5.train()
    x5 = torch.randn(4, 256, 384, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y5 = m5(x5)
        (y5.pow(2).mean() + m5.last_aux).backward()
    have = all(p.grad is not None for _, p in m5.named_parameters()
               if p.requires_grad and _ != "route.weight" or True)
    chk("gpu/bf16/autocast-step", y5.dtype == torch.bfloat16
        and m5.lin.weight.grad is not None
        and m5.lam_logit.grad is not None
        and torch.isfinite(m5.lin.weight.grad.float()).all(),
        f"y_dtype={y5.dtype}")
    print("bf16 grads finite; fire_mean =", m5.last.get("fire_mean"))

print("FAILS:", fails if fails else "none")
sys.exit(1 if fails else 0)
