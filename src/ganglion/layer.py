"""Layer = [sequence-mixing stage: chunk-routed ganglion experts (+shared expert)] + [channel stage: SwiGLU FFN].

Sparsity is spent on the sequence mixer (the research question); the FFN stays dense in v0
(MoE-FFN is a config flag for later, per docs 第三节决策1).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .expert import Expert
from .router import ChunkRouter, chunk_pool
from .utils import RMSNorm

def _rms(t):
    """Detached 0-dim RMS, kept on device so we do not sync on every forward."""
    return t.detach().float().pow(2).mean().sqrt()




def _make_ffn(dim, ffn_mult, kind="swiglu", pk_kwargs=None):
    if kind == "swiglu":
        return SwiGLU(dim, mult=ffn_mult)
    if kind == "pk":
        from .pkffn import PkSwiGLU
        return PkSwiGLU(dim, **dict(pk_kwargs or {}))
    raise ValueError(f"unknown ffn kind: {kind}")


class SwiGLU(nn.Module):
    def __init__(self, dim, mult=4, multiple_of=64):
        super().__init__()
        hidden = int(dim * mult * 2 / 3)
        hidden = ((hidden + multiple_of - 1) // multiple_of) * multiple_of
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class GanglionLayer(nn.Module):
    def __init__(
        self,
        dim,
        chunk,
        expert_specs,          # list: per specialized expert -> list of ganglion specs (pipeline)
        shared_spec=None,      # ganglion-spec list for one always-on shared expert, or None
        fusion="gated",
        gate_biases=None,      # per-expert list of per-ganglion sigmoid bias priors
        router_temperature=1.0,
        router_noise_std=0.1,
        router_mode="top1",    # "top1" (hard) | "dense" (all experts, softmax weighted; docs 19.4 arm 4)
        ffn_mult=4,
        ffn="swiglu",          # "swiglu" | "pk" (product-key memory FFN, docs sec 15)
        pk_kwargs=None,
    ):
        super().__init__()
        self.chunk = chunk
        self.n1 = RMSNorm(dim)
        self.experts = nn.ModuleList(
            [Expert(dim, spec, fusion=fusion, gate_biases=(gate_biases or {}).get(i)) for i, spec in enumerate(expert_specs)]
        )
        self.shared = Expert(dim, shared_spec, fusion=fusion, gate_biases=(gate_biases or {}).get("shared")) if shared_spec else None
        self.router = ChunkRouter(dim, len(expert_specs), temperature=router_temperature, noise_std=router_noise_std, mode=router_mode)
        self.n2 = RMSNorm(dim)
        self.ffn = _make_ffn(dim, ffn_mult, ffn, pk_kwargs)
        self.last = {}

    def forward(self, x):
        B, L, D = x.shape
        rms_in = _rms(x)
        h = self.n1(x)
        xc, feats = chunk_pool(h, self.chunk)          # [B*n, chunk, D], [B*n, D]
        assign, gate, aux = self.router(feats)
        y = torch.zeros_like(xc)
        if self.router.mode == "dense":
            # gate: [n_chunks, n_experts] softmax weights, every expert runs (docs 19.4 arm 4)
            for e, expert in enumerate(self.experts):
                y = y + expert(xc) * gate[:, e:e+1, None]
        else:
            for e, expert in enumerate(self.experts):
                idx = torch.nonzero(assign == e).squeeze(-1)
                if idx.numel() == 0:
                    continue
                y.index_copy_(0, idx, expert(xc[idx]) * gate[idx, None, None])
        if self.shared is not None:
            y = y + self.shared(xc)
        x = x + y.reshape(B, L, D)
        rms_mid = _rms(x)
        x = x + self.ffn(self.n2(x))
        rms_out = _rms(x)
        self.last = {"router": self.router.last, "router_aux_value": aux,
                     # docs 19.5-3: residual growth, read at log time only
                     "act_rms_in": rms_in, "act_rms_seq": rms_mid, "act_rms_out": rms_out}
        return x


class DenseLayer(nn.Module):
    """Baseline: standard transformer layer (full GQA + SwiGLU)."""

    def __init__(self, dim, attn_kwargs, ffn_mult=4, ffn="swiglu", pk_kwargs=None):
        super().__init__()
        from .mixers import GroupedQueryAttention

        self.n1 = RMSNorm(dim)
        self.attn = GroupedQueryAttention(dim, **attn_kwargs)
        self.n2 = RMSNorm(dim)
        self.ffn = _make_ffn(dim, ffn_mult, ffn, pk_kwargs)
        self.last = {}

    def forward(self, x):
        rms_in = _rms(x)
        x = x + self.attn(self.n1(x))
        rms_mid = _rms(x)
        x = x + self.ffn(self.n2(x))
        self.last = {"act_rms_in": rms_in, "act_rms_seq": rms_mid, "act_rms_out": _rms(x)}
        return x


class HeadMixLayer(nn.Module):
    """Baseline: Falcon-H1/Hymba-style intra-layer parallel mixing, no routing, one uniform block."""

    def __init__(self, dim, spec, ffn_mult=4, fusion="concat", ffn="swiglu", pk_kwargs=None):
        super().__init__()
        from .ganglion import Ganglion

        self.n1 = RMSNorm(dim)
        self.mixer = Ganglion(dim, spec, fusion=fusion)
        self.n2 = RMSNorm(dim)
        self.ffn = _make_ffn(dim, ffn_mult, ffn, pk_kwargs)
        self.last = {}

    def forward(self, x):
        rms_in = _rms(x)
        x = self.mixer(self.n1(x))
        rms_mid = _rms(x)
        x = x + self.ffn(self.n2(x))
        self.last = {"act_rms_in": rms_in, "act_rms_seq": rms_mid, "act_rms_out": _rms(x)}
        return x
