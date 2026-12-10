"""Ganglion: parallel heterogeneous mixers + pluggable fusion + residual.

fusion strategies (docs/设计建议.md 第三节决策6):
  static : learnable input-independent softmax weights (ablation baseline)
  gated  : per-branch RMSNorm + input-conditioned sigmoid gates (default, 原策略3)
  concat : per-branch norm + concat + linear projection (head-mix baseline, Hymba-lite)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mixers import make_component
from .utils import RMSNorm


class Ganglion(nn.Module):
    def __init__(self, dim, spec, fusion="gated", gate_bias=None):
        """spec: list of [mixer_kind, kwargs]; gate_bias: optional list[float] sigmoid prior."""
        super().__init__()
        self.fusion = fusion
        self.k = len(spec)
        self.mixers = nn.ModuleList([make_component(kind, dim, **kw) for kind, kw in spec])
        self.branch_norms = nn.ModuleList([RMSNorm(dim) for _ in spec])
        if fusion == "static":
            self.alpha = nn.Parameter(torch.zeros(self.k))
        elif fusion == "gated":
            self.gate = nn.Linear(dim, self.k, bias=True)
            nn.init.zeros_(self.gate.weight)
            bias = torch.zeros(self.k) if gate_bias is None else torch.tensor(gate_bias, dtype=torch.float)
            nn.init.constant_(self.gate.bias, 0.0)
            self.register_buffer("gate_prior", bias)
        elif fusion == "concat":
            self.proj = nn.Linear(dim * self.k, dim, bias=False)
        else:
            raise ValueError(fusion)
        self.last = {}

    def _weights(self, x):
        if self.fusion == "static":
            return F.softmax(self.alpha, dim=0).expand(x.shape[0] * x.shape[1], -1)
        if self.fusion == "gated":
            return torch.sigmoid(self.gate(x.float()) + self.gate_prior.to(x.device))
        return None

    def forward(self, x):
        outs = []
        for m, n in zip(self.mixers, self.branch_norms):
            outs.append(n(m(x)))
        if self.fusion == "concat":
            y = self.proj(torch.cat(outs, dim=-1))
            w = None
        else:
            w = self._weights(x)  # [B,L,k]
            y = sum(w[..., i : i + 1] * outs[i] for i in range(self.k))
        # bookkeeping for observability (detached scalars only)
        with torch.no_grad():
            if w is not None:
                wn = w / w.sum(-1, keepdim=True).clamp_min(1e-6)
                ent = -(wn * (wn + 1e-9).log()).sum(-1)
                self.last = {
                    "gate_mean": w.mean(0).mean(-1).tolist() if self.fusion == "gated" else wn.mean(0).mean(-1).tolist(),
                    "gate_entropy": ent.mean().item(),
                }
            else:
                self.last = {"branch_norm": [o.norm(dim=-1).mean().item() for o in outs]}
        return x + y

    def mixer_backends(self):
        info = []
        for m in self.mixers:
            kind = type(m).__name__
            backend = getattr(getattr(m, "inner", None), "backend", None) or getattr(m, "backend", None)
            info.append((kind, backend))
        return info
