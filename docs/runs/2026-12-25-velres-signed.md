# VelRes with a bounded, signed lookahead

The [signed preset](../../configs/residual/velres_signed.json) replaces the convex read in [bounded VelRes](2026-12-25-velres-bounded.md). All 46 sublayers and the prediction head use the same formula, with separate learned parameters per read.

```text
N(x) = x / sqrt(max(mean(x²), 1e-12))
V(v) = v / sqrt(mean(v²) + 0.05²)
z = b + s dot(w, h) / sqrt(mean(h²) + 1e-6)
μ = 2 tanh(z / 2)
Read(h, v) = N(N(h) + μ V(v))
```

The h-only projection has a zero weight row, a zero bias and the original 0.01 modulation scale. At initialization, μ = 0 and dμ/dz = 1. The normalized position keeps a unit coefficient. The bound applies to the velocity coefficient and permits subtraction. Position updates remain anchored at h. The final MLP writes its position first, then the prediction gate reads the updated h and the incoming v. The read includes the single final RMS normalization.

Keep the two directional gains at 2 sigmoid with initial values 0.05, the four-band G16 retention, the velocity write rate, fixed zero initial velocity and raw branch output. No query or projection onto the tangent plane is used. The [cost record](../../evidence/costs/velres-signed-20261225/velres_signed.json) gives 1,357,200,154 parameters and +0.3146% FLOPs relative to the anchor.

## Execution

The fused read caches μ in the existing control tensor. Its backward reuses the velocity dot product for both the coefficient and velocity gradients and uses 1 − μ² / 4 for the logit derivative. [Tests](../../tests/test_velres_signed.py) check zero initialization, negative and saturating coefficients, the final write location and gradients. The fused and split steps matched bitwise on all eight H100s at 257 and 16,384 tokens per rank. Median CUDA Graph time for one G16 site including backward at 16,384 tokens was 820 µs fused and 974 µs split, using elementwise multiplication as a surrogate branch. The previous query model took 871 µs under the same test.

The [query run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/02ea1fbf) stopped at the owner's request after logging step 1,400. Its checkpoints were removed. The signed run starts from scratch with seed 42, BF16, FA3, ClimbMix order, 23 layers, width 1,536, FFN 6,144 and 12 attention value tables. Keep the native Muon and AdamW schedule and use eight ranks with eight accumulation rounds of eight 2,048-token sequences per rank. Check three untracked updates before the 46,875-step formal run, including the original BPB, CORE-22 and checkpoint schedule.
