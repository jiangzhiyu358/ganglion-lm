# weu-core

WEU (Weight Emission Unit): one operator, two halves.

- The **ANN half** owns the weights (a standard SwiGLU FFN, fp32 or int4
  nibble-packed with per-row symmetric scales).
- The **SNN half** is a discrete gate: for each token it decides which
  contiguous row-blocks of the weight matrices fire. Skipped blocks are
  never read, so the firing ratio `rho` is a *runtime* bandwidth knob --
  change it per token, no retraining, no weight surgery.

At B=1 decode the FFN is memory-bound, so saved bytes convert almost
linearly into saved time. Measured on a Ryzen 7 5800H, 0.55B-shape FFN
stack: the AVX2 int4 kernel alone is ~3.4x faster than fp32 dense, and
adding rho=0.5 block emission reaches ~6.7x. The emission rate itself
pins to its training target (rho* = 0.5 fixed point, observed 0.49-0.53).

## Layout

```
native/            C kernels (weu.h / weu.c), portable + AVX2 builds
python/weu/        ctypes bindings (WeuFFN)
tests/             cross-validation against a torch reference
```

## Build (Windows / MSVC)

```bat
native\build_msvc.bat
```

Produces `weu.dll` (portable) and `weu_avx2.dll`. On Linux/macOS the same
source builds with clang/gcc (`-O2 -fopenmp -shared weu.c`), and the AVX2
variant with `-mavx2 -DWEU_FORCE_AVX2`.

## Use

```python
import numpy as np
from weu import WeuFFN

ff = WeuFFN(dim=2048, nh=5632, block=128, mode="i4",
            q4=q4, k4=k4, v4=v4, sq=sq, sk=sk, sv=sv)  # uint8/int4 buffers
y = ff(x)                    # dense emission (all blocks fire)
y = ff(x, fired=fire_map)    # uint8 map, nh/block entries
```

## Validate

```bash
python tests/test_against_torch.py
```

Checks fp32/int4/fired/rho=0.5 against an exact torch reference
(rel err < 1e-4) and the scalar build against the AVX2 build (bitwise).
