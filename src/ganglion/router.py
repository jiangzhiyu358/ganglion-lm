"""Chunk-level router: one routing decision per contiguous chunk of tokens.

Why chunk-level (docs/设计建议.md 第三节决策2): contiguous chunks keep SSM state semantics
intact (each chunk is a real substring of the sequence), align with segment-level task
semantics, and cut routing/cache cost. top-1 specialized + always-on shared expert.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def chunk_pool(x, chunk):
    """x [B,L,D] -> [B*n, chunk, D] view + pooled feats [B*n, D]."""
    B, L, D = x.shape
    assert L % chunk == 0, f"seq_len {L} must be divisible by chunk {chunk}"
    n = L // chunk
    xc = x.reshape(B * n, chunk, D)
    return xc, xc.mean(dim=1)


class ChunkRouter(nn.Module):
    def __init__(self, dim, n_experts, temperature=1.0, noise_std=0.1, mode="top1"):
        super().__init__()
        self.score = nn.Linear(dim, n_experts)
        self.temperature = temperature
        self.noise_std = noise_std
        # "top1": hard routing (design under test). "dense": every expert runs on
        # every chunk, softmax-weighted (docs 13.6 fourth arm / 19.4, structure
        # gain vs routing gain separation).
        assert mode in ("top1", "dense"), mode
        self.mode = mode
        self.last = {}

    def forward(self, feats):
        logits = self.score(feats.float())
        sel_logits = logits
        if self.training and self.noise_std > 0:
            # Switch-style exploration noise on the hard top-1 choice only; gates stay clean
            sel_logits = logits + self.noise_std * torch.randn_like(logits)
        probs = F.softmax(logits / self.temperature, dim=-1)
        assign = sel_logits.argmax(dim=-1)
        onehot = F.one_hot(assign, probs.shape[-1]).float()
        load = onehot.mean(0)                                   # hard fraction f_e
        soft = probs.mean(0)                                    # P_e (differentiable)
        aux = probs.shape[-1] * (load.detach() * soft).sum()    # switch load-balancing, keeps grad via soft
        if self.mode == "dense":
            gate = probs                                        # [n, E] weighted sum, all experts run
        else:
            gate = probs.gather(-1, assign[:, None]).squeeze(-1)  # selected prob (Switch-style)
        with torch.no_grad():
            ent = -(probs * (probs + 1e-9).log()).sum(-1).mean()
            self.last = {
                "load": load.tolist(),
                "router_entropy": ent.item(),
                "router_aux": aux.item(),
                "mean_gate": gate.mean().item(),
                "mode": self.mode,
                "n_chunks": int(assign.numel()),
                "assign_list": assign.tolist(),  # docs 19.5-2 per-chunk join
                "assign_hist": onehot.sum(0).int().tolist(),
            }
        return assign, gate, aux
