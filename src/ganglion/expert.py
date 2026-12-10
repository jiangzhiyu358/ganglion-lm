"""Expert: serial pipeline of ganglions (the "depth" axis of the design)."""

import torch.nn as nn

from .ganglion import Ganglion
from .utils import RMSNorm


class Expert(nn.Module):
    def __init__(self, dim, ganglion_specs, fusion="gated", gate_biases=None):
        """ganglion_specs: list (pipeline order) of ganglion specs; each spec = [[kind, kw], ...]."""
        super().__init__()
        self.ganglions = nn.ModuleList(
            [
                Ganglion(dim, spec, fusion=fusion, gate_bias=(gate_biases or [None] * len(ganglion_specs))[i])
                for i, spec in enumerate(ganglion_specs)
            ]
        )
        self.out_norm = RMSNorm(dim)

    def forward(self, x):
        for g in self.ganglions:
            x = g(x)
        return self.out_norm(x)
