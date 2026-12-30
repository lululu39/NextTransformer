# Simple VelRes + alpha with orthogonal velocity mixing

[Preset](../../configs/residual/velres_simple_g16_alpha_orthogonal.json) ·
[Plugin](../../nexttransformer/methods/velres_simple_g16_alpha_orthogonal/) ·
[Kernels](../../nexttransformer/methods/velres_simple_g16/kernels.py) ·
[Measurements](artifacts/velres-alpha-orthogonal-20261230.json)

This is a **benchmark only**. The preceding [single-stream experiment](2026-12-30-orthogonal-g16-training.md)
was stopped by request at logged step 2,810. The 2K and 2.5K checkpoints
and the pinned 2K copy were removed. The run history remains available.

## Change from the parent

[Simple VelRes + alpha](2026-12-28-velres-simple-g16-alpha.md) keeps its
position update, normalized signed read, independent final readout, 49
projection rows per sublayer, and initial gates μ = 0, β = η = 0.5, α = 0.05.
Each attention or FFN sublayer has its own static, trainable 16 × 16 A.
Only the retained velocity rotates across groups of 96 channels.

```text
S = A - Aᵀ
ΔQ = solve(I - S, 2 S)
Q = I + ΔQ
u = α F(q)
h' = h + u
V = β ⊙ v
v' = V + ΔQ @ V + η ⊙ u
```

The 46 matrices start at zero and belong to the residual AdamW group
(peak LR 0.000848528137423857, zero weight decay). The first matrix always
acts on v0 = 0, so its gradient is identically zero. With nonzero branches
and active reads, the other 45 matrices received nonzero gradients. The
head consumes the last updated pair without introducing a 47th rotation.
Scheduled BPB logging through [the existing launcher](../../launch/train_single_stream_forgetting.py)
includes gate histograms and per-site Q diagnostics under `rotation/`.

The [Cayley implementation](../../nexttransformer/methods/single_stream_g16_orthogonal/)
caches one batched FP32 solve per parameter version. All eight accumulation
rounds share it. The fused write keeps the original FP32 multiply-add for
the base term. The correction uses BF16 tensor cores with FP32 accumulation.
Both states are stored as BF16. In backward, the rotation adjoint feeds only
the old velocity and β. The new write uses the direct velocity gradient.
A separate one-warp kernel computes the history gradients and per-token
matrix contributions. This keeps the signed read's original reduction
order and avoids excess register use in the normalization backward.

## Checks

- The formal control-flow check passed with zero relative difference.
  [Calibration](../../evidence/costs/velres-simple-g16-alpha-ortho-20261230/velres_simple_g16_alpha_orthogonal.json)
  gives 1,359,311,519 parameters (+11,776) and 0.714% more training FLOPs
  per token than Dense, with FFN 6144. The two existing presets only
  refresh their shared source fingerprints and proof paths.
- With Q = I, all shared parameters and complete model logits matched
  bitwise, both at initialization and with randomized nonzero branches
  and gate projections. At the kernel boundary h, v, q and gates also
  matched bitwise. The gradient of the input gate vector passed a
  relative L2 threshold of 1e-6. All other shared gradients matched bitwise.
- [Numerical tests](../../tests/test_velres_simple_g16.py) covered 257
  and 16,384 tokens, internal boundaries and the terminal read on eight
  GPUs. For nonidentity rotations, a double-precision oracle with the
  specified BF16 operand and state rounding gave maximum relative L2
  errors of 0.000086 forward and 0.00333 backward. Minimum gradient cosine
  was 0.9999944, including 0.9999965 for A. The maximum FP32 orthogonality
  error across 46 sampled rotations was 3.66e-8. Compiled PTX included
  BF16 MMA instructions in both directions.
- As a separate precision sensitivity check, removing the BF16 operand
  rounding from the reference rotation changed the readout scale gradient
  by up to 1.35% in a single sample. Across all 32 cases the joint relative
  L2 difference for the scales was 0.137%. The largest relative difference
  for A in that comparison was 0.313%.
- A capped CORE-22 smoke check covered 463 distinct batch/length pairs.
  Subsequent eight-rank FSDP backward produced 308 finite parameter gradients.

## Same-node throughput

The native DDP benchmark used eight H100 80 GB GPUs, BF16, FA3, the
repository [lockfile](../../uv.lock), seed 42, 23 layers, width 1536,
FFN 6144 and the parent's 46,875-step schedule. Fixed synthetic input,
eight 2,048-token sequences per GPU and eight accumulation rounds gave
1,048,576 tokens per optimizer update. The table uses the median of six
updates after three warmups, taking the slowest rank per update. Timings
include backward, synchronization and the native optimizer. They exclude
data loading, validation and checkpoint writes. Updates were discarded.

| Method | Seconds/update | Tokens/s | MFU | Peak allocated GiB/GPU |
| --- | ---: | ---: | ---: | ---: |
| SimpleHC Fast, 2 streams | 1.944 | 539,347 | 31.91% | 45.74 |
| Simple VelRes + alpha | 2.027 | 517,405 | 30.73% | 49.34 |
| Simple VelRes + alpha + orthogonal velocity | 2.061 | 508,706 | 30.26% | 49.35 |

Adding rotation cost 34.7 ms/update (1.71%). The first fused prototype
cost about 75 ms extra. The optimized version remains below the 32% MFU
target. SimpleHC Fast predicts four sublayers of gates together and writes
the pair of streams once per group. This gives 12 projection groups for
46 sublayers. Simple VelRes refreshes its gates from the newest h and
writes both states at every sublayer. These measurements isolate the cost
of adding Q to VelRes. They do not isolate each difference with SimpleHC.

## FFN activation replay and optional fused readout

The [updated plugin](../../nexttransformer/methods/velres_simple_g16_alpha_orthogonal/__init__.py)
uses the same [FFN implementation](../../nexttransformer/methods/single_stream_g16_dual_step_read/replay.py)
as the single-stream G16 model for BF16 CUDA training. Backward rebuilds
the squared ReLU during its derivative calculation. Neither FFN matrix
multiply is replayed. Removing one saved BF16 tensor of shape
16,384 × 6,144 per layer saves 4.3125 GiB across 23 layers per GPU.

For an additional exact optimization, pass `--speedups readout`. With
training targets present, the signed read sends its already normalized
state straight to the LM head. The upstream kernel fuses the logit cap
and cross entropy. It keeps BF16 logits and row statistics for backward.
Evaluation and requests for logits retain the original capped FP32 output.
The training command controls this option and records it for resume.
The FFN change alone requires no extra flags.

[Full-batch measurements](artifacts/velres-ortho-ffn-20261230.json) use
the same eight-GPU setup and timing protocol as above. The original row
comes from revision `2b34d27`. All updates used synthetic inputs and
were discarded. No formal training was launched.

| Orthogonal VelRes | Seconds/update | Tokens/s | MFU | Peak allocated GiB/GPU |
| --- | ---: | ---: | ---: | ---: |
| Original | 2.061 | 508,706 | 30.26% | 49.35 |
| FFN replay | 1.953 | 536,796 | 31.93% | 45.03 |
| FFN replay and fused readout | 1.837 | 570,907 | 33.96% | 39.04 |

All 72 training microbatches per rank dispatched the fused loss in the
last row. For comparisons of residual mechanisms, match these execution
optimizations across models or report the settings separately.

FFN outputs and input and weight gradients matched bitwise at 257 and
16,384 rows. With active rotations and nonzero projections, the full model
matched the original per-token loss including ignored targets and the
checked gradients of the LM head, both final FFN projections, final gate
projection and readout gate projection. Logits and evaluation loss also
matched. The capped CORE-22 smoke check and subsequent eight-rank FSDP
backward passed. [Recalibration](../../evidence/costs/velres-ortho-ffn-20261230/velres_simple_g16_alpha_orthogonal.json)
preserved all parameters, protocol settings and theoretical FLOPs.
