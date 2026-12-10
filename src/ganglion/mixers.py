"""Sequence mixers: GQA (full / sliding window), Mamba2 (with pure-torch fallback), causal gated depthwise conv.

All mixers take x [B, L, D] and return [B, L, D]. The Mamba fallback is a simplified
selective-SSM reference implementation (correct semantics, slow scan) used only when
mamba-ssm is not importable; real training runs must use the Triton path.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import RMSNorm, apply_rope_half, build_rope_cache


class GroupedQueryAttention(nn.Module):
    def __init__(self, dim, head_dim=64, heads=8, kv_heads=2, window=None, rope_theta=10000.0):
        super().__init__()
        assert dim % 64 == 0 or True  # head_dim independent of dim
        self.h, self.kvh, self.hd = heads, kv_heads, head_dim
        self.window = window
        self.rope_theta = rope_theta
        self.q = nn.Linear(dim, heads * head_dim, bias=False)
        self.k = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.v = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.o = nn.Linear(heads * head_dim, dim, bias=False)
        self._rope = {}
        self._band = None
        self._band_len = -1

    def _cache_rope(self, L, device, dtype):
        key = L
        if key not in self._rope or self._rope[key][0].device != device:
            cos, sin = build_rope_cache(L, self.hd, self.rope_theta, device)
            self._rope[key] = (cos.to(dtype), sin.to(dtype))
        return self._rope[key]

    def _band_mask(self, L, device):
        # Cache grows to the largest L seen; always return an exact [L,L] slice.
        if self._band is None or self._band_len < L or self._band.device != device:
            M = max(L, self._band_len)
            i = torch.arange(M, device=device).view(-1, 1)
            j = torch.arange(M, device=device).view(1, -1)
            self._band = (j <= i) & (i - j <= self.window)  # [M,M] bool, True = attend
            self._band_len = M
        return self._band[:L, :L]

    def forward(self, x):
        B, L, _ = x.shape
        q = self.q(x).view(B, L, self.h, self.hd).transpose(1, 2)
        k = self.k(x).view(B, L, self.kvh, self.hd).transpose(1, 2)
        v = self.v(x).view(B, L, self.kvh, self.hd).transpose(1, 2)
        cos, sin = self._cache_rope(L, x.device, q.dtype)
        q = apply_rope_half(q, cos, sin)
        k = apply_rope_half(k, cos, sin)
        if self.kvh != self.h:
            rep = self.h // self.kvh
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if self.window is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=self._band_mask(L, x.device))
        y = y.transpose(1, 2).reshape(B, L, self.h * self.hd)
        return self.o(y)


class SimplifiedSelectiveSSM(nn.Module):
    """Reference selective-SSM (Mamba-like) in pure PyTorch. Dev/smoke only."""

    def __init__(self, dim, expand=2, d_state=8, conv_kernel=4):
        super().__init__()
        self.e = int(dim * expand)
        self.d_state = d_state
        self.in_proj = nn.Linear(dim, 2 * self.e, bias=False)
        self.conv = nn.Conv1d(self.e, self.e, conv_kernel, groups=self.e, padding=conv_kernel - 1, bias=False)
        self.dt = nn.Linear(self.e, self.e)
        self.b_proj = nn.Linear(self.e, d_state, bias=False)
        self.c_proj = nn.Linear(self.e, d_state, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.arange(1.0, d_state + 1.0).repeat(self.e, 1)))
        self.D = nn.Parameter(torch.ones(self.e))
        self.out_proj = nn.Linear(self.e, dim, bias=False)
        self.last_state_norm = 0.0

    def forward(self, x):
        B, L, _ = x.shape
        xin, gate = self.in_proj(x).chunk(2, dim=-1)
        xin = xin.transpose(1, 2)
        xin = self.conv(xin)[:, :, :L].transpose(1, 2)
        xin = F.silu(xin)
        delta = F.softplus(self.dt(xin))                       # [B,L,E]
        bmat = self.b_proj(xin)                                 # [B,L,dS]
        cmat = self.c_proj(xin)                                 # [B,L,dS]
        A = -self.A_log.exp()                                   # [E,dS]
        def _scan(xin_, delta_, bmat_, cmat_, A_, D_):
            h_ = xin_.new_zeros(B, self.e, self.d_state)
            ys = []
            for t in range(L):
                dt = delta_[:, t]
                decay = torch.exp(dt.unsqueeze(-1) * A_)
                inc = dt.unsqueeze(-1) * xin_[:, t].unsqueeze(-1) * bmat_[:, t].unsqueeze(1)
                h_ = h_ * decay + inc
                ys.append((h_ * cmat_[:, t].unsqueeze(1)).sum(-1) + D_ * xin_[:, t])
            return torch.stack(ys, dim=1), h_
        if self.training and x.is_cuda:
            from torch.utils.checkpoint import checkpoint
            y, h = checkpoint(_scan, xin, delta, bmat, cmat, A, self.D, use_reentrant=False)
        else:
            y, h = _scan(xin, delta, bmat, cmat, A, self.D)
        self.last_state_norm = h.norm(dim=-1).mean().item()
        return self.out_proj(y * F.silu(gate))


class Mamba2Mixer(nn.Module):
    """Mamba2 via mamba-ssm pure-Triton path (use_mem_eff_path=False; the fused CUDA conv path is
    not built on Windows), else the pure-torch fallback."""

    _cls = None

    @classmethod
    def _load(cls):
        if cls._cls is not None:
            return cls._cls
        import os
        import sys
        import types

        if "mamba_ssm.modules.mamba2" not in sys.modules:
            for sp in list(sys.path):
                cand = os.path.join(sp, "mamba_ssm")
                if os.path.isdir(os.path.join(cand, "modules")):
                    pkg = types.ModuleType("mamba_ssm")
                    pkg.__path__ = [cand]
                    sys.modules["mamba_ssm"] = pkg
                    break
        from mamba_ssm.modules.mamba2 import Mamba2

        cls._cls = Mamba2
        return Mamba2

    def __init__(self, dim, expand=2, d_state=64, d_conv=4, headdim=64, ngroups=8, chunk_size=256, use_impl="auto"):
        super().__init__()
        self.backend = "fallback"
        if use_impl in ("auto", "mamba_ssm"):
            try:
                Mamba2 = Mamba2Mixer._load()
                self.inner = Mamba2(
                    d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand,
                    headdim=headdim, ngroups=ngroups, chunk_size=chunk_size, use_mem_eff_path=False,
                )
                self.backend = "mamba_ssm_triton"
                return
            except Exception:
                if use_impl == "mamba_ssm":
                    raise
        self.inner = SimplifiedSelectiveSSM(dim, expand=expand, d_state=min(d_state, 16))

    def forward(self, x):
        return self.inner(x)


class CausalGatedConv(nn.Module):
    """Depthwise causal conv with SiLU gate: cheap local-pattern mixer."""

    def __init__(self, dim, kernel=4, expand=1):
        super().__init__()
        self.e = int(dim * expand)
        self.conv = nn.Conv1d(self.e, self.e, kernel, groups=self.e, padding=kernel - 1, bias=False)
        self.gate_conv = nn.Conv1d(self.e, self.e, kernel, groups=self.e, padding=kernel - 1, bias=False)
        self.inp = nn.Linear(dim, self.e, bias=False) if self.e != dim else nn.Identity()
        self.out = nn.Linear(self.e, dim, bias=False)

    def forward(self, x):
        L = x.shape[1]
        u = self.inp(x).transpose(1, 2)
        c = self.conv(u)[:, :, :L]
        g = self.gate_conv(u)[:, :, :L]
        return self.out((c * F.silu(g)).transpose(1, 2))


def delta_rule_chunked(q, k, v, beta, chunk=64):
    """Pure delta rule (no forget gate), chunked form. Differentiable torch.

    q,k,v: [B,H,L,D]  beta: [B,H,L]  -> o [B,H,L,D] with recurrent state S (Dk,Dv)
    per (b,h): S_t = S + k outer beta*(v - k@S); o = q@S. Chunk algebra:
      M = I + tril_strict((beta*K) K^T);  [W|U] = M^-1 [beta*K | beta*V]
      o   = tril_incl(Q K^T) U + Q S
      S   = S - W^T S + K^T U        (i.e. S + K^T (U - W S))
    """
    B, H, L, Dk = q.shape
    Dv = v.shape[-1]
    q = q * (Dk ** -0.5)
    NC = (L + chunk - 1) // chunk
    pad = NC * chunk - L
    if pad:
        z = lambda n: q.new_zeros(B, H, pad, n)
        q = torch.cat([q, z(Dk)], 2)
        k = torch.cat([k, z(Dk)], 2)
        v = torch.cat([v, z(Dv)], 2)
        beta = torch.cat([beta, beta.new_zeros(B, H, pad)], 2)
    shp = lambda t, n: t.view(B * H, NC, chunk, n)
    Q, K, V, Bt = shp(q, Dk), shp(k, Dk), shp(v, Dv), beta.reshape(B * H, NC, chunk)
    idx = torch.arange(chunk, device=q.device)
    strict = idx[:, None] > idx[None, :]          # [C,C] lower excl diag
    S = q.new_zeros(B * H, Dk, Dv)
    outs = []
    I = torch.eye(chunk, device=q.device, dtype=q.dtype)
    for i in range(NC):
        Ki, Qi, Vi, bi = K[:, i], Q[:, i], V[:, i], Bt[:, i]
        bk = bi.unsqueeze(-1) * Ki
        A = (bk @ Ki.transpose(-1, -2)) * strict   # strictly-lower part of (beta K) K^T
        rhs = torch.cat([bk, bi.unsqueeze(-1) * Vi], dim=-1)   # [BH,C,Dk+Dv]
        sol = torch.linalg.solve_triangular(I + A, rhs, upper=False, unitriangular=True)
        W, U = sol[..., :Dk], sol[..., Dk:]
        u = U - W @ S                              # in-chunk u_t = beta_t (v_t - k_t S_t)
        o = (Qi @ Ki.transpose(-1, -2)).tril() @ u + Qi @ S
        S = S + K[:, i].transpose(-1, -2) @ u
        outs.append(o)
    o = torch.stack(outs, dim=1).reshape(B * H, NC * chunk, Dv)[:, :L]
    return o.view(B, H, L, Dv)


class DeltaNetMixer(nn.Module):
    """DeltaNet linear-attention mixer (pure torch chunked kernel; fla triton path is
    broken on triton-windows 3.9). head_dim small so the 64x64 batched solves stay cheap."""

    def __init__(self, dim, head_dim=64, heads=None, chunk=64, use_gate=False):
        super().__init__()
        self.h = heads or max(1, dim // head_dim)
        self.hd = head_dim
        self.chunk = chunk
        self.qk = nn.Linear(dim, 2 * self.h * head_dim, bias=False)
        self.v = nn.Linear(dim, self.h * head_dim, bias=False)
        self.b = nn.Linear(dim, self.h, bias=False)
        self.out = nn.Linear(self.h * head_dim, dim, bias=False)
        self.o_norm = RMSNorm(head_dim)

    def forward(self, x):
        B, L, _ = x.shape
        q, k = self.qk(x).chunk(2, dim=-1)
        q = q.view(B, L, self.h, self.hd).transpose(1, 2)
        k = F.normalize(k.view(B, L, self.h, self.hd).transpose(1, 2), dim=-1)
        v = self.v(x).view(B, L, self.h, self.hd).transpose(1, 2)
        beta = torch.sigmoid(self.b(x)).transpose(1, 2)
        with torch.autocast("cuda", enabled=False):
            f32 = lambda t: t.contiguous().float()
            o = delta_rule_chunked(f32(q), f32(k), f32(v), f32(beta), self.chunk)
        o = self.o_norm(o.to(v.dtype)).transpose(1, 2).reshape(B, L, self.h * self.hd)
        return self.out(o)


MIXERS = {
    "gqa": GroupedQueryAttention,
    "mamba2": Mamba2Mixer,
    "conv": CausalGatedConv,
    "delta": DeltaNetMixer,
}


def make_mixer(kind, dim, **kw):
    if kind not in MIXERS:
        raise ValueError(f"unknown mixer {kind!r}, options: {sorted(MIXERS)}")
    return MIXERS[kind](dim, **kw)


class Chain(nn.Module):
    """Sequential composition of components with per-stage residual+norm: A -> B -> C."""

    def __init__(self, dim, parts):
        super().__init__()
        self.mixers = nn.ModuleList([make_component(k, dim, **kw) for k, kw in parts])
        self.norms = nn.ModuleList([RMSNorm(dim) for _ in parts])

    def forward(self, x):
        for m, n in zip(self.mixers, self.norms):
            x = x + n(m(x))
        return x


class Par(nn.Module):
    """Parallel composition with per-branch norm + concat projection: (A || B)."""

    def __init__(self, dim, parts):
        super().__init__()
        self.mixers = nn.ModuleList([make_component(k, dim, **kw) for k, kw in parts])
        self.norms = nn.ModuleList([RMSNorm(dim) for _ in parts])
        self.proj = nn.Linear(dim * len(parts), dim, bias=False)

    def forward(self, x):
        outs = [n(m(x)) for m, n in zip(self.mixers, self.norms)]
        return self.proj(torch.cat(outs, dim=-1))


def make_component(kind, dim, **kw):
    """Recursive topology builder: base mixers plus 'chain' and 'par' composites.

    parts = list of [kind, kwargs] for composites, enabling arbitrary serial/parallel
    topologies like (conv -> mamba2) || gqa inside one ganglion branch slot.
    """
    if kind == "chain":
        return Chain(dim, kw["parts"])
    if kind == "par":
        return Par(dim, kw["parts"])
    return make_mixer(kind, **kw | {"dim": dim})
