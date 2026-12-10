# WEU: Weight Emission as a Runtime Bandwidth Knob

Paper skeleton for the Weight Emission Unit operator. Numbers cite the design
doc (`WEU权重发射算子设计.md`) sections; artifacts live in `scripts/bench_weu_*`
and `runs/`.

## Thesis (one sentence)

An FFN whose weights are *emitted* block-by-block by a discrete gate
(SNN-style) trained alongside the dense path (ANN) gives a **runtime**
bandwidth knob: the firing ratio rho, once trained to a target, stays pinned
at inference, and every skipped block's bytes are never read -- converting
directly into decode-time savings on bandwidth-bound hardware without
retraining or weight surgery.

## Contributions

1. **Operator definition** (doc 五): ANN = weight learning + emission decision;
   SNN side = discrete per-token block firing; one matmul, shared hidden
   activations (light-branch v3). Not two networks; one operator, two roles.
2. **Fixed-point emission control** (10.12~10.20): proportional controller on
   rho with delta-relative scoring pins the firing rate to rho* (observed
   0.49~0.53 at target 0.5 across runs/seeds; 10.16 seed robustness).
3. **Quality boundary map** (10.19~10.20): saturated tasks: rho=0.5 costs
   +0.15% (near-free). Capacity-bound open tasks: emission rate IS the
   capacity budget (25.03 vs 53.85 val loss gap at dim384); the gap is a
   capacity wall, not an optimization failure. Honest framing = strength.
4. **Speed ledger, three arenas** (10.21~10.27):
   - CPU B=1: f32 emission x1.4~2.0 (10.24); int4+AVX2 x3.4~3.9 dense,
     x5.9~8.5 with emission (10.26) -- kernels in `weu-core/native`.
   - Offload (model > VRAM, PCIe): x2.0 at rho=0.35 with slab batching (10.22).
   - GPU-resident: crossover at dim~5.5~6k measured (10.25/10.27); x1.06~1.78
     beyond it, CUDA Graph/C++ path only.
5. **Batch routing (B>1), conditional cash-out** (10.28, corrected): the first
   pass had a capacity bug (grouped arm ran full B rows) and wrongly read as a
   negative result. Re-measured with cap=ceil(rho*B*1.25) and a multi-level
   grid (B 64~4096, block 128/256, rho 0.35/0.5): grouped GEMM under CUDA
   Graphs turns profitable at block>=256 and rho<=0.35 from B~192, holding
   x1.1~1.2 up to B=4096; rho=0.5 and small blocks still lose (x0.6~0.87).
   Fused mega-kernel is upside, not a prerequisite. Methodology lesson kept:
   sparse arms must state their FLOPs budget explicitly before any
    does not cash out conclusion.

## Related work positions (doc 三点五, 五点五)

- vs MoE: routing over experts vs emission within one dense FFN; no expert
  duplication, gate is content-timing, not content-choice of sub-networks.
- vs sparsity pruning (static): rho is per-token, runtime-adjustable.
- vs SNN deployment: no neuromorphic hardware required; event mechanism is a
  gating discipline on standard silicon (doc 三).
- vs quantization: orthogonal axis, composes multiplicatively (10.26: 4x bytes
  x ~2x emission = 6~8x time).

## Evaluation plan

- Done: capacity/quality matrix (zh/smoke, 2k~6k steps, seeds), CPU/offload/GPU
  speed benches, AVX2 vs scalar kernel study, library cross-validation vs
  torch (4.2e-8 rel err).
- In flight (10.29+): scale-up arms dim512/L8 x6000 steps, dense vs
  fire+cap -- tests scale-invariance of the capacity wall shape.
- Needed for submission: 1B-class quality point (budget), int8 CPU control
  row, llama.cpp integration demo (product track).

## Artifact checklist for release

- [x] C kernels: portable + AVX2, single source (weu-core/native)
- [x] ctypes bindings + torch-parity tests
- [x] packaging smoke: pyproject in place; import + backend auto-select verified
      (pip build deferred to clean Linux/CI)
- [x] one-command demo bench: `examples/bench_rho.py` -- 4-layer dim2048 on
      5800H: f32 dense 18.4 ms/tok, i4 dense 4.7 (x3.9), rho=0.35 i4 2.6 ms/tok
- [x] design doc as supplementary material
