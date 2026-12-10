"""WEU v3: weight-block pre-emission operator (设计文档《WEU权重发射算子设计.md》第五/十节).

One module, three modes sharing identical weights (fair three-arm A/B):
  dense : plain block MLP reference (no gating, full compute)
  post  : v2 post-gate (full dense compute + activation-side event gate, 0 compute saved)
  fire  : v3 pre-emission (membrane over routing current decides which W blocks run;
          un-fired blocks are never gathered -> real skipping)

v3 semantics (decisions 1-4 in the doc):
  - threshold == quantum: fire <=> |v| >= Delta (no separate theta)
  - single signed membrane, leaky, reset after emission
  - forward fully discrete; backward = explicit STE + learnable alpha/lam/route
  - Delta driven by a non-differentiable firing-rate controller toward rho* (curriculum)

GPU wall-clock notes (doc 10.8): the L-step membrane recurrence is launch-bound,
not FLOP-bound. On CUDA the loop body is captured into a CUDA graph
(make_graphed_callables, bit-exact vs eager) lazily per (mode, B, L) key; CPU
stays eager so the mini experiments are unaffected. The block-gather loop reads
the fire mask with ONE nonzero->cpu sync instead of two per block.
"""

import functools
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

try:                                   # fused recurrence path (GPU only)
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice as _ld
    _HAS_TRITON = True
except Exception:                      # pragma: no cover
    _HAS_TRITON = False


# ---- graphable recurrence bodies (module level: tensor-only args, static
# ---- scalars bound via functools.partial so CUDA graphs see one shape) ----

def _fire_loop(i, lam, delta, alpha, beta_t, eps_t, amp, explore_on, v0=None):
    """Signed leaky membrane over routing current -> per-block emission.

    Returns (fire [B,L,Bn] bool, gate [B,L,Bn], v_last [B,Bn]).
    """
    B, L, N = i.shape
    v = i.new_zeros(B, N) if v0 is None else v0.to(i.dtype)
    fires, clean, gates = [], [], []
    for t in range(L):
        v = lam * v + i[:, t]
        q = v / delta
        a = q.trunc().clamp(-amp, amp)        # clean emission: also drives the reset
        fire = a != 0
        a_use = a
        if explore_on:
            explore = (torch.rand_like(q) < eps_t) & ~fire
            a_use = torch.where(explore, torch.sign(v) + (v == 0).to(v.dtype), a)
            clean.append(fire)              # pre-explore mask: what the controller should lock
        a_ste = q + (a_use - q).detach()    # explicit STE: forward integer, backward identity
        gates.append(alpha * torch.tanh(beta_t * a_ste / amp))
        fires.append(a_use != 0)
        v = v - delta * a                   # reset on the CLEAN amplitude: explore is a
                                            # pure output event, membrane trajectory == eval
    fire_t = torch.stack(fires, dim=1)
    g_t = torch.stack(gates, dim=1)
    if not explore_on:
        return fire_t, fire_t, g_t, v       # no explore -> clean == full
    return fire_t, torch.stack(clean, dim=1), g_t, v


def _post_loop(h, lam, dq, beta_t, train_t, amp, theta, gamma):
    """v2 post-gate recurrence; train/eval gate blended via train_t (0/1 tensor)
    so a single captured graph serves both modes. Same math as the branchy version."""
    B, L, D = h.shape
    v = h.new_zeros(B, D)
    gs = []
    for t in range(L):
        v = lam * v + h[:, t]
        q = v / dq
        a = q.trunc().clamp(-amp, amp)
        s_soft = torch.sigmoid(gamma * (v.abs() - theta))
        s_hard = (v.abs() >= theta).to(v.dtype)
        s = s_soft * train_t + s_hard * (1.0 - train_t)
        a_ste = q + (a - q).detach()
        gs.append(torch.tanh(beta_t * (a_ste * s) / amp))
        v = v - s * dq * a
    return torch.stack(gs, dim=1)


class WeightEmissionUnit(nn.Module):
    def __init__(self, dim, block=64, mode="fire", amp=3,
                 beta0=1.0, beta1=8.0, beta_anneal=1200,
                 rho_target=0.5, rho_warm=200, rho_anneal=800,
                 ctrl_every=10, ctrl_eps=0.15, delta0=0.8, delta_min=0.05, delta_max=8.0,
                 eps_explore=0.0, gamma_proxy=4.0,
                 delta_rel=False, s_mom=0.05,
                 aux_bal=1.0, aux_burst=0.3,
                 theta_post=0.8, gamma_post=8.0):
        super().__init__()
        assert mode in ("dense", "post", "fire")
        assert dim % block == 0, "dim must split evenly into blocks"
        self.dim, self.G, self.Bn, self.mode = dim, block, dim // block, mode
        self.amp = amp
        self.lin = nn.Linear(dim, dim)          # the emitted weight matrix, stored blockwise
        self.route = nn.Linear(dim, self.Bn)    # D x B small routing projection (fire/post only)
        self.lam_logit = nn.Parameter(torch.zeros(self.Bn))
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("delta", torch.full((self.Bn,), float(delta0)))
        self.register_buffer("rho_ema", torch.full((self.Bn,), float(rho_target)))
        self.register_buffer("fwd", torch.zeros((), dtype=torch.long))
        self.theta_post, self.gamma_post = theta_post, gamma_post
        self.beta0, self.beta1, self.beta_anneal = beta0, beta1, beta_anneal
        self.rho_target, self.rho_warm, self.rho_anneal = rho_target, rho_warm, rho_anneal
        self.ctrl_every, self.ctrl_eps = ctrl_every, ctrl_eps
        self.delta_min, self.delta_max = delta_min, delta_max
        # quantum relativization (10.9 fix): delta becomes units of mean |i| via a
        # slow EMA, so the controller keeps authority when activations shrink.
        self.delta_rel, self.s_mom = bool(delta_rel), float(s_mom)
        if self.delta_rel:
            self.register_buffer("s_ema", torch.zeros(()))
        self.eps_explore, self.gamma_proxy = eps_explore, gamma_proxy
        self.aux_bal, self.aux_burst = aux_bal, aux_burst
        self.last = {}
        self.last_aux = None
        self._graph_cache = {}     # (kind, Bt, L, dev) -> graphed callable or eager fn
        self._dev_bufs = {}        # (dev, name) -> persistent 0-dim tensor for schedules
        self._triton_broken = False
        self._fwd_i = 0            # python mirror of the fwd buffer: reading the
                                   # CUDA buffer costs a host sync on every call

    # ---- scalar schedules through persistent device buffers (no per-call H2D) ----
    def _dev_buf(self, dev, name, val):
        key = (str(dev), name)
        t = self._dev_bufs.get(key)
        if t is None:
            t = torch.zeros((), device=dev)
            self._dev_bufs[key] = t
        t.fill_(float(val))
        return t

    def _graphed(self, key, fn, samples, grad_mask):
        """Lazily CUDA-graph `fn` for this shape key; fall back to eager on
        non-CUDA devices or any capture failure."""
        hit = self._graph_cache.get(key)
        if hit is not None:
            return hit
        call = fn
        if samples[0].is_cuda:
            try:
                si = tuple(s.detach().clone().requires_grad_(bool(m))
                           for s, m in zip(samples, grad_mask))
                # capture runs on side streams; the per-stream autocast cache
                # is incompatible with graph recording -> disable during capture
                cache_prev = torch.is_autocast_cache_enabled()
                torch.set_autocast_cache_enabled(False)
                try:
                    call = torch.cuda.make_graphed_callables(fn, si)
                finally:
                    torch.set_autocast_cache_enabled(cache_prev)
            except Exception:
                call = fn
                self.last["_graph_err"] = (traceback.format_exc(limit=6)
                                           .strip().splitlines()[-3:])
        self._graph_cache[key] = call
        return call

    # ---- schedules (in *forward-call* units; grad accum makes several calls per step) ----
    def _beta(self):
        p = min(1.0, self._fwd_i / max(1, self.beta_anneal))
        return self.beta0 + (self.beta1 - self.beta0) * p

    def _rho_now(self):
        f = self._fwd_i
        if f <= self.rho_warm:
            return 1.0
        p = min(1.0, (f - self.rho_warm) / max(1, self.rho_anneal))
        return 1.0 + (self.rho_target - 1.0) * p

    def forward(self, x, state=None):
        if self.mode == "dense":
            return F.silu(self.lin(x))
        if self.mode == "post":
            return self._post(x)
        return self._fire(x, state)

    # ---- v3: membrane over routing current, block-sparse emission ----
    def _fire(self, x, state=None):
        Bt, L, D = x.shape
        lam = torch.sigmoid(self.lam_logit)
        i = self.route(x).float()               # [Bt,L,Bn]; fp32 keeps graph dtype
                                                # stable under autocast
        beta_t = self._dev_buf(x.device, "beta", self._beta())
        eps_t = self._dev_buf(x.device, "eps", self.eps_explore if self.training else 0.0)
        # clone: controller in-place delta update must not bump the version the
        # step's backward relies on (eager path); graph path copies it anyway
        delta = self.delta.detach().clone()
        s_ref = None
        if self.delta_rel:
            with torch.no_grad():
                s_now = i.abs().mean()
                fresh = self.s_ema <= 0
                s_ref = torch.where(fresh, s_now, self.s_ema).clamp_min(1e-12)
                if self.training:
                    self.s_ema.copy_(torch.where(
                        fresh, s_now,
                        (1.0 - self.s_mom) * self.s_ema + self.s_mom * s_now))
            delta = delta * s_ref
        explore_on = self.eps_explore > 0
        fire = g = v = None
        if state is not None:
            # decode path (doc 5.4/10.14): membrane carried across single-token
            # calls; eager loop for the recurrence, production _block_emit
            # kernel for the emission. Controller stays off (eval semantics).
            fn = functools.partial(_fire_loop, amp=self.amp, explore_on=False,
                                   v0=state.get("v"))
            fire, firec, g, v = fn(i, lam, delta, self.alpha, beta_t, eps_t)
            with torch.no_grad():
                state["v"] = v
                state["frv"] = firec.float().mean(dim=(0, 1))   # [Bt,Bn] device
                state["nfired"] = firec.sum().to(torch.int64)
        elif _HAS_TRITON and x.is_cuda and not self._triton_broken:
            try:
                fire, firec, g, v = _fire_fused(i, lam, delta, self.alpha, beta_t, eps_t,
                                                self.amp, explore_on)
            except Exception:
                fire = None                           # permanent fallback below
                self.last["_kernel_err"] = traceback.format_exc(limit=6)
                self._triton_broken = True
        if fire is None:                              # CUDA graph / eager fallback
            fn = functools.partial(_fire_loop, amp=self.amp, explore_on=explore_on)
            call = self._graphed(("fire", Bt, L, str(x.device)), fn,
                                 (i, lam, delta, self.alpha, beta_t, eps_t),
                                 (True, True, False, True, False, False))
            fire, firec, g, v = call(i, lam, delta, self.alpha, beta_t, eps_t)

        wt, b = self.lin.weight.t(), self.lin.bias   # wt: [in, out]; block b = columns slice
        y = None
        # match the dense arm's autocast semantics: the block GEMM consumes the
        # activation in the autocast dtype (otherwise fire silently runs fp32 and
        # loses tensor cores / diverges from the dense arm)
        if torch.is_autocast_enabled():
            x_eff = x.to(torch.get_autocast_dtype("cuda"))
        else:
            x_eff = x
        if _HAS_TRITON and x.is_cuda and fire.is_cuda and not self._triton_broken:
            try:                                # device-only dispatch: no nonzero,
                # no host round trips
                y = _block_emit(x_eff, fire.to(torch.int8), g, wt.contiguous(), b)
            except Exception:                   # no host round trips
                y = None
                self.last["_kernel_err"] = traceback.format_exc(limit=6)
                self._triton_broken = True
        if y is None:
            y = torch.zeros_like(x_eff)
            # host-dispatch fallback (CPU / no-triton): one sync + one H2D total;
            # permute puts block first so nonzero groups each block's rows.
            nz = fire.permute(2, 0, 1).detach().nonzero().to("cpu")
            if nz.numel():
                counts = torch.bincount(nz[:, 0], minlength=self.Bn)
                starts = torch.zeros(self.Bn, dtype=torch.long)
                starts[1:] = torch.cumsum(counts[:-1], 0)
                nzd = nz.to(x.device)
                lin = (nzd[:, 1] * L + nzd[:, 2]) * self.Bn + nzd[:, 0]
                gv_all = g.reshape(-1)[lin]
                for b_idx in range(self.Bn):
                    c = int(counts[b_idx])
                    if c == 0:
                        continue
                    st = int(starts[b_idx])
                    rows = nzd[st:st + c, 1:]
                    gv = gv_all[st:st + c]
                    sl = slice(b_idx * self.G, (b_idx + 1) * self.G)
                    xs = x_eff[rows[:, 0], rows[:, 1]]
                    u = F.silu(xs @ wt[:, sl] + b[sl])
                    y[rows[:, 0], rows[:, 1], sl] = gv.unsqueeze(-1) * u
        if self.training:
            # controller locks the CLEAN rate: deploy-time rho == rho*
            self._bookkeeping_fire(x, i, v, firec, g, s_ref)
        else:
            with torch.no_grad():
                self.last = {"fire_mean": firec.float().mean().item(), "mode": "fire"}
        return y

    def _bookkeeping_fire(self, x, i, v_last, fire, g, s_ref=None):
        n = self.Bn
        fr = fire.float().mean(dim=(0, 1))                     # hard firing rate per block
        with torch.no_grad():
            self.rho_ema.mul_(0.8).add_(0.2 * fr)
            self._fwd_i += 1
            self.fwd.fill_(self._fwd_i)
            rho_now = self._rho_now()
            if self._fwd_i % self.ctrl_every == 0:             # decision 4: rate controller
                ratio = (self.rho_ema / rho_now).clamp(1 / (1 + self.ctrl_eps), 1 + self.ctrl_eps)
                self.delta.mul_(ratio).clamp_(self.delta_min, self.delta_max)
            # one host transfer for all scalar metrics (each .item() would sync)
            vals = [fr.mean(), fr.min(), fr.max(), self.delta.mean(),
                    self.delta.min(), self.delta.max()]
            if s_ref is not None:
                vals.append(s_ref)
            stats = torch.stack(vals).tolist()
            self.last = {"fire_mean": stats[0], "fire_min": stats[1],
                         "fire_max": stats[2], "delta_mean": stats[3],
                         "delta_min": stats[4], "delta_max": stats[5],
                         "beta": self._beta(), "rho_now": rho_now}
            if s_ref is not None:
                self.last["scale"] = stats[6]
            cap = getattr(self, "route_cap", 0.0)
            if cap > 0:      # projection clamp: no runaway row -> no s_ref spiral
                nrm = self.route.weight.norm(dim=1, keepdim=True)
                self.route.weight.data.mul_((cap / nrm.clamp_min(1e-12)).clamp(max=1.0))
        # aux losses (differentiable paths: soft proxy p of |v| vs delta; burst one-sided upper bound)
        denom = self.delta if s_ref is None else self.delta * s_ref
        p = torch.sigmoid(self.gamma_proxy * (v_last.abs() / denom - 1.0))
        soft = p.mean(dim=0)                                   # [Bn] differentiable
        aux_bal = n * (fr.detach() * soft).sum()               # switch-style load balance
        rho_now = self._rho_now()
        aux_burst = F.relu(fr - rho_now).pow(2).mean()         # over-emission clamp (forward-level)
        self.last_aux = self.aux_bal * aux_bal + self.aux_burst * aux_burst

    # ---- v2 control: dense compute + activation-side event gate (saves nothing) ----
    def _post(self, x):
        Bt, L, D = x.shape
        h = F.silu(self.lin(x))                                # full dense compute, always
        lam = torch.sigmoid(self.lam_logit.repeat_interleave(self.G)[:D])  # per-channel membrane
        beta_t = self._dev_buf(x.device, "beta", self._beta())
        train_t = self._dev_buf(x.device, "train", 1.0 if self.training else 0.0)
        dq = self.delta_scalar(D)
        h32 = h.float()                                        # graph dtype stability
        fn = functools.partial(_post_loop, amp=self.amp, theta=self.theta_post,
                               gamma=self.gamma_post)
        call = self._graphed(("post", Bt, L, str(x.device)), fn,
                             (h32, lam, dq, beta_t, train_t),
                             (True, True, False, False, False))
        g = call(h32, lam, dq.detach(), beta_t, train_t)
        if self.training:
            with torch.no_grad():
                self._fwd_i += 1
                self.fwd.fill_(self._fwd_i)
                self.last = {"gate_mean": g.abs().mean().item(), "mode": "post"}
        return h * (1 + self.alpha * g)

    def delta_scalar(self, D):
        # v2 control uses a fixed channel quantum (no controller): reuse block deltas broadcast
        return self.delta.repeat_interleave(self.G)[:D] if D % self.G == 0 else self.delta.mean()


if _HAS_TRITON:

    @triton.jit
    def _fire_fwd_k(I, POST, A, G, R, FC, LAM, DELTA, ALPHA, BETA, EPS,
                    B, L, N: tl.constexpr, NB: tl.constexpr,
                    AMP: tl.constexpr, EXPLORE: tl.constexpr):
        """One program = one batch row; the whole L-step recurrence runs in
        registers over NB lanes -> one launch replaces thousands of eager kernels."""
        b = tl.program_id(0)
        idx = tl.arange(0, NB)
        m = idx < N
        lam = tl.load(LAM + idx, mask=m, other=0.0)
        delta = tl.load(DELTA + idx, mask=m, other=1.0)
        alpha = tl.load(ALPHA)
        beta = tl.load(BETA)
        eps = tl.load(EPS)
        v = tl.zeros([NB], tl.float32)
        base = b * L * N
        for t in range(L):
            p = base + t * N + idx
            cur = tl.load(I + p, mask=m, other=0.0)
            v = lam * v + cur
            q = v / delta
            a = tl.where(q >= 0, tl.floor(q), -tl.floor(-q))
            a = tl.minimum(tl.maximum(a, -AMP), AMP)
            a_use = a
            if EXPLORE:
                fire_pre = a != 0
                tl.store(FC + p, fire_pre.to(tl.int8), mask=m)   # clean mask for controller stats
                r = tl.load(R + p, mask=m, other=1.0)
                forced = tl.where(v > 0, 1.0, tl.where(v < 0, -1.0, 1.0))
                a_use = tl.where((r < eps) & (~fire_pre), forced, a)
            th = _ld.tanh(beta * a_use / AMP)
            tl.store(G + p, alpha * th, mask=m)
            tl.store(A + p, a_use, mask=m)
            v = v - delta * a               # clean-amplitude reset (trajectory == eval)
            tl.store(POST + p, v, mask=m)

    @triton.jit
    def _fire_bwd_k(GG, A, PV, GVL, DI, DL, DA, LAM, DELTA, ALPHA, BETA,
                    B, L, N: tl.constexpr, NB: tl.constexpr, AMP: tl.constexpr):
        """Adjoint of the recurrence. STE makes the gate value == tanh(beta*a/AMP)
        (a integer, detached), so grads need only POST, A and the incoming gate
        grad; u = dL/d(v_pre at t), initialized with the grad of the v_last output."""
        b = tl.program_id(0)
        idx = tl.arange(0, NB)
        m = idx < N
        lam = tl.load(LAM + idx, mask=m, other=0.0)
        delta = tl.load(DELTA + idx, mask=m, other=1.0)
        alpha = tl.load(ALPHA)
        beta = tl.load(BETA)
        P = tl.load(GVL + b * N + idx, mask=m, other=0.0)   # P_{L-1} = dL/d v_last
        Uprev = tl.zeros([NB], tl.float32)                  # U_{t+1}
        dlam = tl.zeros([NB], tl.float32)
        dalpha = tl.zeros([NB], tl.float32)
        base = b * L * N
        for tt in range(L):
            t = L - 1 - tt
            p = base + t * N + idx
            a = tl.load(A + p, mask=m, other=0.0)
            w = tl.load(GG + p, mask=m, other=0.0)
            post = tl.load(PV + p, mask=m, other=0.0)
            th = _ld.tanh(beta * a / AMP)
            # v_t -> gate (via q, STE identity): d g/d v = alpha*beta*(1-th^2)/(AMP*delta)
            du = w * alpha * beta * (1.0 - th * th) / (AMP * delta)
            dlam += Uprev * post          # v_{t+1} = lam*post_t + i  ->  dlam += U_{t+1}*post_t
            U = du + P                    # U_t = gate part + membrane-through-post part
            tl.store(DI + p, U, mask=m)
            dalpha += w * th
            P = lam * U                   # P_{t-1} = lam * U_t
            Uprev = U
        tl.atomic_add(DL + idx, dlam, mask=m)
        tl.atomic_add(DA, tl.sum(dalpha))

    class _FireFusedFn(torch.autograd.Function):
        """(fire, gate, v_last) from the routing current via two fused kernels.

        Same math as _fire_loop (bit-level for the integer mask; tanh may differ
        in last ulp). delta/beta/eps are non-differentiable, as in the design."""

        @staticmethod
        def forward(ctx, i, lam, delta, alpha, beta_t, eps_t, amp, explore_on):
            i = i.contiguous()
            B, L, N = i.shape
            NB = triton.next_power_of_2(N)
            post = torch.empty_like(i)
            a_buf = torch.empty_like(i)
            g = torch.empty_like(i)
            exp_act = explore_on and float(eps_t) > 0
            rnd = torch.rand_like(i) if exp_act else i
            # FC: clean (pre-explore) mask for controller stats only; aliased to
            # a_buf when unused (kernel stores FC before overriding a).
            fc_buf = torch.empty((B, L, N), dtype=torch.int8, device=i.device) if exp_act else a_buf
            _fire_fwd_k[(B,)](i, post, a_buf, g, rnd, fc_buf, lam, delta, alpha, beta_t,
                              eps_t, B, L, N, NB, float(amp), explore_on)
            ctx.save_for_backward(lam, delta, alpha, beta_t, a_buf, post)
            ctx.amp = float(amp)
            fire = a_buf != 0
            firec = (fc_buf != 0) if exp_act else fire
            return fire, firec, g, post[:, L - 1]

        @staticmethod
        def backward(ctx, gf, gfc, gg, gvl):
            lam, delta, alpha, beta_t, a_buf, post = ctx.saved_tensors
            B, L, N = post.shape
            NB = triton.next_power_of_2(N)
            di = torch.empty_like(post)
            dlam = torch.zeros_like(lam)
            dalpha = torch.zeros((), device=post.device, dtype=post.dtype)
            _fire_bwd_k[(B,)](gg.contiguous(), a_buf, post, gvl.contiguous(), di,
                              dlam, dalpha, lam, delta, alpha, beta_t,
                              B, L, N, NB, ctx.amp)
            return di, dlam, None, dalpha, None, None, None, None


def _fire_fused(i, lam, delta, alpha, beta_t, eps_t, amp, explore_on):
    if not _HAS_TRITON or not i.is_cuda:
        fn = functools.partial(_fire_loop, amp=amp, explore_on=explore_on)
        return fn(i, lam, delta, alpha, beta_t, eps_t)
    return _FireFusedFn.apply(i, lam, delta, alpha, beta_t, eps_t, amp, explore_on)


if _HAS_TRITON:
    # ---- sync-free block dispatch: compact fired rows per block on device,
    # grouped gather-GEMM fwd/bwd on fixed-capacity grids (early exit). No
    # nonzero(), no host round trips: the only way skipping pays at these sizes.

    @triton.jit
    def _emit_compact_k(FIRE, LIST, COUNTS, NT, C: tl.constexpr,
                        N: tl.constexpr, BLK: tl.constexpr):
        """One program per block: deterministically compacts fired token ids."""
        b = tl.program_id(0)
        c = 0
        for s in range(0, NT, BLK):
            t = s + tl.arange(0, BLK)
            f = tl.load(FIRE + t * N + b, mask=t < NT, other=0).to(tl.int32)
            pos = c + tl.cumsum(f, axis=0) - 1
            keep = (f != 0) & (t < NT)
            tl.store(LIST + b * C + pos, t.to(tl.int32), mask=keep)
            c += tl.sum(f)
        tl.store(COUNTS + b, c)

    @triton.jit
    def _emit_fwd_k(LIST, COUNTS, X, WT, BIAS, G, U, Y,
                    NT, C: tl.constexpr, D: tl.constexpr, N: tl.constexpr,
                    GS: tl.constexpr, M: tl.constexpr, BK: tl.constexpr):
        b = tl.program_id(0)
        off0 = tl.program_id(1) * M
        c = tl.load(COUNTS + b)
        if off0 >= c:
            return
        rows = off0 + tl.arange(0, M)
        mr = rows < c
        tok = tl.load(LIST + b * C + rows, mask=mr, other=0)
        og = tl.arange(0, GS)
        k = tl.arange(0, BK)
        acc = tl.zeros([M, GS], tl.float32)
        for k0 in range(0, D, BK):
            a = tl.load(X + tok[:, None] * D + (k0 + k)[None, :],
                        mask=mr[:, None], other=0.0)
            w = tl.load(WT + (k0 + k)[:, None] * D + b * GS + og[None, :])
            acc = tl.dot(a, w, acc, input_precision="ieee")
        acc += tl.load(BIAS + b * GS + og)[None, :]
        u = acc * tl.sigmoid(acc)                       # silu
        tl.store(U + (b * C + rows)[:, None] * GS + og[None, :], acc,
                 mask=mr[:, None])
        gv = tl.load(G + tok * N + b, mask=mr, other=0.0)
        tl.store(Y + tok[:, None] * D + b * GS + og[None, :],
                 u * gv[:, None], mask=mr[:, None])

    @triton.jit
    def _emit_bwd_dx_k(LIST, COUNTS, DY, WT, U, G, DX, DG, DB,
                       NT, C: tl.constexpr, D: tl.constexpr, N: tl.constexpr,
                       GS: tl.constexpr, M: tl.constexpr, BK: tl.constexpr):
        b = tl.program_id(0)
        off0 = tl.program_id(1) * M
        c = tl.load(COUNTS + b)
        if off0 >= c:
            return
        rows = off0 + tl.arange(0, M)
        mr = rows < c
        tok = tl.load(LIST + b * C + rows, mask=mr, other=0)
        og = tl.arange(0, GS)
        dy = tl.load(DY + tok[:, None] * D + b * GS + og[None, :],
                     mask=mr[:, None], other=0.0)
        z = tl.load(U + (b * C + rows)[:, None] * GS + og[None, :],
                    mask=mr[:, None], other=0.0).to(tl.float32)
        sig = tl.sigmoid(z)
        u = z * sig
        gv = tl.load(G + tok * N + b, mask=mr, other=0.0).to(tl.float32)
        tl.store(DG + tok * N + b, tl.sum(dy * u, axis=1), mask=mr)
        # chain in fp32, hand dot operands back in dy's dtype for tensor cores
        v = (dy.to(tl.float32) * gv[:, None] * sig
             * (1.0 + z * (1.0 - sig))).to(dy.dtype)
        k = tl.arange(0, BK)
        for k0 in range(0, D, BK):
            w = tl.load(WT + (k0 + k)[None, :] * D + b * GS + og[:, None])
            da = tl.dot(v, w, input_precision="ieee")   # [M, BK]
            tl.atomic_add(DX + tok[:, None] * D + (k0 + k)[None, :], da,
                          mask=mr[:, None])
        tl.atomic_add(DB + b * GS + og,
                      tl.sum(tl.where(mr[:, None], v, 0.0).to(tl.float32),
                             axis=0))

    @triton.jit
    def _emit_bwd_dw_k(LIST, COUNTS, X, DY, U, G, DW,
                       NT, C: tl.constexpr, D: tl.constexpr, N: tl.constexpr,
                       GS: tl.constexpr, BN: tl.constexpr, BR: tl.constexpr):
        b = tl.program_id(0)
        n0 = tl.program_id(1) * BN
        c = tl.load(COUNTS + b)
        n = n0 + tl.arange(0, BN)
        mn = n < D
        og = tl.arange(0, GS)
        acc = tl.zeros([GS, BN], tl.float32)
        for r0 in range(0, c, BR):
            rows = r0 + tl.arange(0, BR)
            mr = rows < c
            tok = tl.load(LIST + b * C + rows, mask=mr, other=0)
            dy = tl.load(DY + tok[:, None] * D + b * GS + og[None, :],
                         mask=mr[:, None], other=0.0)
            z = tl.load(U + (b * C + rows)[:, None] * GS + og[None, :],
                        mask=mr[:, None], other=0.0).to(tl.float32)
            gv = tl.load(G + tok * N + b, mask=mr, other=0.0).to(tl.float32)
            sig = tl.sigmoid(z)
            v = (dy.to(tl.float32) * gv[:, None] * sig
                 * (1.0 + z * (1.0 - sig))).to(dy.dtype)
            a = tl.load(X + tok[:, None] * D + n[None, :],
                        mask=mr[:, None] & mn[None, :], other=0.0)
            acc = tl.dot(tl.trans(v), a, acc, input_precision="ieee")
        tl.store(DW + n[:, None] * D + b * GS + og[None, :], tl.trans(acc),
                 mask=mn[:, None])

    class _BlockEmitFn(torch.autograd.Function):
        """y = gate * silu(x_block_gathered @ W_block + b_block), scattered back.

        fire/weights/gates all stay on device; shapes are fixed capacity
        (C = Bt*L per block), so no host sync anywhere in fwd or bwd."""

        @staticmethod
        def forward(ctx, x, fire8, g, wt, bias):
            x = x.contiguous()
            Bt, L, D = x.shape
            N = fire8.shape[2]
            NT = Bt * L
            C = NT
            GS = D // N
            dev = x.device
            # run the block GEMMs in the activation dtype (bf16 under autocast ->
            # tensor cores); grads are handed back in the inputs' fp32 domain
            dt = x.dtype
            wt_c = wt.to(dt)
            bias_c = bias.to(dt)
            g_c = g.to(dt)
            lst = torch.empty(N * C, dtype=torch.int32, device=dev)
            cnts = torch.empty(N, dtype=torch.int32, device=dev)
            U = torch.empty((N * C, GS), dtype=dt, device=dev)
            y = torch.zeros_like(x)
            _emit_compact_k[(N,)](fire8, lst, cnts, NT, C, N, 512)
            grid = (N, triton.cdiv(C, 32))
            _emit_fwd_k[grid](lst, cnts, x.reshape(NT, D), wt_c, bias_c, g_c, U,
                              y.reshape(NT, D), NT, C, D, N, GS, 32, 64)
            ctx.save_for_backward(lst, cnts, x, wt_c, U, g_c, wt, g, bias)
            ctx.dims = (NT, C, D, N, GS)
            return y

        @staticmethod
        def backward(ctx, dy):
            lst, cnts, x, wt_c, U, g_c, wt_f, g_f, bias_f = ctx.saved_tensors
            NT, C, D, N, GS = ctx.dims
            dy = dy.contiguous().reshape(NT, D)
            xf = x.reshape(NT, D)          # x saved contiguous from forward
            dx = torch.zeros(xf.shape, dtype=torch.float32, device=x.device)
            dg = torch.zeros(g_f.shape, dtype=torch.float32, device=x.device)
            db = torch.zeros(bias_f.shape, dtype=torch.float32, device=x.device)
            dw = torch.empty(wt_f.shape, dtype=torch.float32, device=x.device)
            _emit_bwd_dx_k[(N, triton.cdiv(C, 32))](
                lst, cnts, dy, wt_c, U, g_c, dx, dg, db, NT, C, D, N, GS, 32, 64)
            _emit_bwd_dw_k[(N, triton.cdiv(D, 128))](
                lst, cnts, xf, dy, U, g_c, dw, NT, C, D, N, GS, 128, 32)
            return dx.to(x.dtype).view(x.shape), None, dg, dw, db


def _block_emit(x, fire8, g, wt, bias):
    return _BlockEmitFn.apply(x, fire8, g, wt, bias)


if _HAS_TRITON:
    # FFN emission kernels (doc 10.15): same sync-free grouped-dispatch recipe
    # as the mixer, two stages because down() mixes hidden blocks across the
    # batch of fired pairs -> fp32 atomic accumulation into Y.

    @triton.jit
    def _ffn_fwd1_k(LIST, COUNTS, X, GW, UW, GV, H,
                    C: tl.constexpr, D: tl.constexpr, N: tl.constexpr,
                    GS: tl.constexpr, M: tl.constexpr, BK: tl.constexpr):
        b = tl.program_id(0)
        off0 = tl.program_id(1) * M
        c = tl.load(COUNTS + b)
        if off0 >= c:
            return
        rows = off0 + tl.arange(0, M)
        mr = rows < c
        tok = tl.load(LIST + b * C + rows, mask=mr, other=0)
        og = tl.arange(0, GS)
        k = tl.arange(0, BK)
        accg = tl.zeros([M, GS], tl.float32)
        accu = tl.zeros([M, GS], tl.float32)
        gwb = GW + (b * GS + og[:, None]) * D + k[None, :]
        uwb = UW + (b * GS + og[:, None]) * D + k[None, :]
        for k0 in range(0, D, BK):
            mk = (k0 + k) < D
            a = tl.load(X + tok[:, None] * D + (k0 + k)[None, :],
                        mask=mr[:, None] & mk[None, :], other=0.0)
            gwt = tl.load(gwb + k0, mask=mk[None, :], other=0.0)
            uwt = tl.load(uwb + k0, mask=mk[None, :], other=0.0)
            accg = tl.dot(a, tl.trans(gwt), accg, input_precision="ieee")
            accu = tl.dot(a, tl.trans(uwt), accu, input_precision="ieee")
        gv = tl.load(GV + tok * N + b, mask=mr, other=0.0).to(accg.dtype)
        h = accg * tl.sigmoid(accg) * accu * gv[:, None]        # g * silu(a) * u
        slot = b * C + rows
        tl.store(H + slot[:, None] * GS + og[None, :], h.to(H.dtype.element_ty),
                 mask=mr[:, None])

    @triton.jit
    def _ffn_fwd2_k(LIST, COUNTS, H, DW, Y, HID,
                    C: tl.constexpr, D: tl.constexpr, N: tl.constexpr,
                    GS: tl.constexpr, M: tl.constexpr, BD: tl.constexpr):
        b = tl.program_id(0)
        off0 = tl.program_id(1) * M
        d0 = tl.program_id(2) * BD
        c = tl.load(COUNTS + b)
        if off0 >= c:
            return
        rows = off0 + tl.arange(0, M)
        mr = rows < c
        tok = tl.load(LIST + b * C + rows, mask=mr, other=0)
        og = tl.arange(0, GS)
        od = tl.arange(0, BD)
        hb = tl.load(H + (b * C + rows)[:, None] * GS + og[None, :],
                     mask=mr[:, None], other=0.0)
        md = (d0 + od) < D
        wd = tl.load(DW + (d0 + od)[:, None] * HID + (b * GS + og)[None, :],
                     mask=md[:, None], other=0.0)             # [BD, GS]
        acc = tl.dot(hb, tl.trans(wd), input_precision="ieee")   # [M, BD] fp32
        tl.atomic_add(Y + tok[:, None] * D + (d0 + od)[None, :], acc,
                      mask=mr[:, None] & md[None, :])


def _ffn_emit(x, fire8, g, gw, uw, dww, G):
    """y = sum_b g_b * (silu(x@Wg_b)*(x@Wu_b)) @ Wd_b over fired blocks.

    x [Bt,L,D]; fire8/g [Bt,L,N]; gw/uw [N*G, D]; dww [D, N*G]. Single
    grouped-grid launch per stage, zero host syncs (10.15)."""
    Bt, L, D = x.shape
    N = fire8.shape[2]
    NT = Bt * L
    C = NT
    # mirror the autocast semantics of the host loop / dense arm: the block
    # GEMMs run in the weight dtype (x is fp32 residual stream, weights bf16
    # in decode); triton tl.dot has no autocast, so cast explicitly.
    x2 = x.reshape(NT, D).to(gw.dtype).contiguous()
    dev = x.device
    lst = torch.empty(N * C, dtype=torch.int32, device=dev)
    cnts = torch.empty(N, dtype=torch.int32, device=dev)
    Hb = torch.empty(N * C, G, dtype=x2.dtype, device=dev)
    Y = torch.zeros(NT, D, dtype=torch.float32, device=dev)
    _emit_compact_k[(N,)](fire8.reshape(NT, N), lst, cnts, NT, C, N, 512)
    grid = (N, triton.cdiv(C, 32))
    _ffn_fwd1_k[grid](lst, cnts, x2, gw, uw, g.reshape(NT, N), Hb,
                      C, D, N, G, 32, 64)
    _ffn_fwd2_k[(N, triton.cdiv(C, 32), triton.cdiv(D, 64))](
        lst, cnts, Hb, dww, Y, N * G, C, D, N, G, 32, 64)
    return Y.reshape(Bt, L, D).to(x.dtype)


class WeuSwiGLU(WeightEmissionUnit):
    """WEU emission over the SwiGLU FFN (doc 10.14 lever a: coverage).

    Same one-module philosophy: ANN owns gate/up/down weights; the signed
    membrane over routing current decides WHICH hidden-dim blocks emit for
    this token. Block b = hidden columns [b*G:(b+1)*G] of gate/up rows and
    down columns. Training: dense GEMMs x per-block gate (identical math,
    tensor cores); decode: fired blocks only -> FFN weight traffic scales
    with rho*, and FFN is the dominant byte pool at dim>=384.
    """

    def __init__(self, dim, block=64, hidden=None, mult=4, multiple_of=64,
                 amp=3, beta0=1.0, beta1=8.0, beta_anneal=1200,
                 rho_target=0.5, rho_warm=200, rho_anneal=800,
                 ctrl_every=10, ctrl_eps=0.15, delta0=0.8,
                 delta_min=0.05, delta_max=8.0, delta_rel=True, s_mom=0.05,
                 eps_explore=0.0, gamma_proxy=4.0,
                 aux_bal=1.0, aux_burst=0.3, route_cap=0.0):
        nn.Module.__init__(self)
        self.route_cap = float(route_cap)
        if hidden is None:
            hidden = int(dim * mult * 2 / 3)
            hidden = ((hidden + multiple_of - 1) // multiple_of) * multiple_of
        assert hidden % block == 0, "hidden must split evenly into blocks"
        self.dim, self.G, self.Bn, self.mode = dim, block, hidden // block, "fire"
        self.hidden = hidden
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        self.route = nn.Linear(dim, self.Bn)
        self.lam_logit = nn.Parameter(torch.zeros(self.Bn))
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("delta", torch.full((self.Bn,), float(delta0)))
        self.register_buffer("rho_ema", torch.full((self.Bn,), float(rho_target)))
        self.register_buffer("fwd", torch.zeros((), dtype=torch.long))
        self.amp = amp
        self.beta0, self.beta1, self.beta_anneal = beta0, beta1, beta_anneal
        self.rho_target, self.rho_warm, self.rho_anneal = rho_target, rho_warm, rho_anneal
        self.ctrl_every, self.ctrl_eps = ctrl_every, ctrl_eps
        self.delta_min, self.delta_max = delta_min, delta_max
        self.delta_rel, self.s_mom = bool(delta_rel), float(s_mom)
        if self.delta_rel:
            self.register_buffer("s_ema", torch.zeros(()))
        self.eps_explore, self.gamma_proxy = eps_explore, gamma_proxy
        self.aux_bal, self.aux_burst = aux_bal, aux_burst
        self.last = {}
        self.last_aux = None
        self._graph_cache = {}
        self._dev_bufs = {}
        self._triton_broken = False
        self._fwd_i = 0

    def forward(self, x, state=None):
        return self._fire(x, state)

    def _fire(self, x, state=None):
        Bt, L, D = x.shape
        lam = torch.sigmoid(self.lam_logit)
        i = self.route(x).float()
        beta_t = self._dev_buf(x.device, "beta", self._beta())
        eps_t = self._dev_buf(x.device, "eps", self.eps_explore if self.training else 0.0)
        delta = self.delta.detach().clone()
        s_ref = None
        if self.delta_rel:
            with torch.no_grad():
                s_now = i.abs().mean()
                fresh = self.s_ema <= 0
                s_ref = torch.where(fresh, s_now, self.s_ema).clamp_min(1e-12)
                if self.training:
                    self.s_ema.copy_(torch.where(
                        fresh, s_now,
                        (1.0 - self.s_mom) * self.s_ema + self.s_mom * s_now))
            delta = delta * s_ref
        explore_on = self.eps_explore > 0
        fire = g = v = None
        if state is not None:
            fn = functools.partial(_fire_loop, amp=self.amp, explore_on=False,
                                   v0=state.get("v"))
            fire, firec, g, v = fn(i, lam, delta, self.alpha, beta_t, eps_t)
            with torch.no_grad():
                state["v"] = v
                state["frv"] = firec.float().mean(dim=(0, 1))
                state["nfired"] = firec.sum().to(torch.int64)
            return self._emit_state(x, firec, g)
        if _HAS_TRITON and x.is_cuda and not self._triton_broken:
            try:
                fire, firec, g, v = _fire_fused(i, lam, delta, self.alpha, beta_t,
                                                eps_t, self.amp, explore_on)
            except Exception:
                fire = None
                self._triton_broken = True
        if fire is None:
            fn = functools.partial(_fire_loop, amp=self.amp, explore_on=explore_on)
            call = self._graphed(("fire", Bt, L, str(x.device)), fn,
                                 (i, lam, delta, self.alpha, beta_t, eps_t),
                                 (True, True, False, True, False, False))
            fire, firec, g, v = call(i, lam, delta, self.alpha, beta_t, eps_t)
        gh = g.repeat_interleave(self.G, dim=-1)
        h = F.silu(self.gate(x)) * self.up(x)
        y = self.down((h * gh.to(h.dtype)).to(h.dtype))
        if self.training:
            self._bookkeeping_fire(x, i, v, firec, g, s_ref)
        else:
            with torch.no_grad():
                self.last = {"fire_mean": firec.float().mean().item(), "mode": "fire_ffn"}
        return y

    def _emit_state(self, x, firec, g):
        """decode/prefill with held membrane: fired hidden blocks only.
        down mixes blocks, so each fired block accumulates into y."""
        Bt, L, D = x.shape
        if _HAS_TRITON and x.is_cuda and not self._triton_broken:
            try:
                return _ffn_emit(x.contiguous(), firec.to(torch.int8), g,
                                 self.gate.weight, self.up.weight,
                                 self.down.weight, self.G)
            except Exception:
                if isinstance(self.last, dict):
                    self.last["_ffn_err"] = traceback.format_exc(limit=8)
                self._triton_broken = True
        y = torch.zeros(Bt, L, D, device=x.device, dtype=x.dtype)
        nz = firec.permute(2, 0, 1).detach().nonzero()
        if nz.numel():
            counts = torch.bincount(nz[:, 0], minlength=self.Bn)
            starts = torch.zeros(self.Bn, dtype=torch.long)
            starts[1:] = torch.cumsum(counts[:-1], 0)
            gw, uw, dw = self.gate.weight, self.up.weight, self.down.weight
            for b_idx in range(self.Bn):
                c = int(counts[b_idx])
                if c == 0:
                    continue
                s0 = int(starts[b_idx])
                rows = nz[s0:s0 + c, 1:]
                sl = slice(b_idx * self.G, (b_idx + 1) * self.G)
                xs = x[rows[:, 0], rows[:, 1]]
                hb = F.silu(xs @ gw[sl].t()) * (xs @ uw[sl].t())
                hb = hb * g[rows[:, 0], rows[:, 1], b_idx].unsqueeze(-1).to(hb.dtype)
                y[rows[:, 0], rows[:, 1]] += hb @ dw[:, sl].t()
        return y
