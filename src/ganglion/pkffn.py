"""Product-key memory FFN (M1): parametric associative memory + half-size local MLP.

Replaces the dense SwiGLU slot in HeadMixLayer/DenseLayer. Design follows Lample et al.
2019 (product-key memory) with the iso-param variant used in our docs section 15:
memory block (~440K params/layer) + SwiGLU(mult=2.5) local path, total ~= 4x FFN budget.

Product-key trick: N virtual slots = n1 x n2 with only n1 + n2 stored key halves;
score(u,v) = q1.h . K1[u] + q2.h . K2[v], top-k over the flattened product, softmax
weights, read from a per-head value table. Pointwise in time -> causality is free.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layer import SwiGLU


class PkSwiGLU(nn.Module):
    def __init__(self, dim, ffn_mult=4, heads=2, n1=32, n2=32, topk=16,
                 head_q=96, head_v=128, local_mult=2.5):
        super().__init__()
        assert head_q % 2 == 0, "query dim splits into two sub-key halves"
        self.h, self.n1, self.n2, self.k = heads, n1, n2, topk
        self.dq, self.dv = head_q, head_v
        self.q = nn.Linear(dim, heads * head_q, bias=False)
        # key halves: (heads, n_i, dq/2); value table: (heads, n1*n2, dv)
        self.K1 = nn.Parameter(torch.randn(heads, n1, head_q // 2) * 0.02)
        self.K2 = nn.Parameter(torch.randn(heads, n2, head_q // 2) * 0.02)
        self.V = nn.Parameter(torch.randn(heads, n1 * n2, head_v) * 0.02)
        self.out = nn.Linear(heads * head_v, dim, bias=False)
        self.local = SwiGLU(dim, mult=local_mult)
        # tensor (no host sync): fraction of virtual slots touched by top-k this forward
        self.last_hit_frac = None

    def forward(self, x):
        B, L, D = x.shape
        q = self.q(x).view(B * L, self.h, self.dq)
        q1, q2 = q.split(self.dq // 2, dim=-1)
        # per-head additive scores over the product table
        s1 = torch.einsum("thq,hnq->thn", q1, self.K1)   # [T, h, n1]
        s2 = torch.einsum("thq,hnq->thn", q2, self.K2)   # [T, h, n2]
        tot = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).view(B * L, self.h, -1)  # [T,h,N]
        idx = tot.topk(self.k, dim=-1)             # values+indices
        w = F.softmax(idx.values, dim=-1)          # [T,h,k]
        flat = idx.indices
        with torch.no_grad():
            uniq = torch.unique(flat.reshape(-1)).numel()
            self.last_hit_frac = uniq / float(self.n1 * self.n2)
        rows = (torch.arange(self.h, device=x.device) * (self.n1 * self.n2)).view(1, self.h, 1)
        vals = self.V.reshape(self.h * self.n1 * self.n2, self.dv)[(flat + rows).flatten()]
        vals = vals.view(B * L, self.h, self.k, self.dv)
        mem = self.out((vals * w.unsqueeze(-1)).sum(2).reshape(B * L, self.h * self.dv))
        return mem.view(B, L, D) + self.local(x)
