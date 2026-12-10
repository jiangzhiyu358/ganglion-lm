"""WEU: Weight Emission Unit runtime kernels.

An ANN holds the weights; a discrete emission gate decides, per token, which
contiguous row-blocks of the FFN weights participate. Skipped blocks are
never read, so the firing ratio rho is a runtime bandwidth knob.
"""
from .core import WeuFFN, load_native

__all__ = ["WeuFFN", "load_native"]
__version__ = "0.1.0"
