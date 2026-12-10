import math

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (self.w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps))).type_as(x)


def build_rope_cache(seq_len, head_dim, theta=10000.0, device=None):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)  # [L, hd/2]
    return freqs.cos()[None, None], freqs.sin()[None, None]  # [1,1,L,hd/2]


def apply_rope_half(x, cos, sin):
    """x: [B,H,L,hd] with half-split rope convention."""
    hd = x.shape[-1]
    x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def per_module_params(model, top=1):
    """Param breakdown by top-level attribute (embed/layers/head...)."""
    out = {}
    for name, mod in model.named_children():
        out[name] = sum(p.numel() for p in mod.parameters())
    return out
