# Single-stream G16 with aligned write and retention gates

The [Dual G16 preset](../../configs/residual/single_stream_g16_dual.json)
extends [G16 uniform](2026-12-28-single-stream-g16-uniform.md) with one
write gate per token and channel group. Each attention and FFN sublayer
owns a single independent 1,536 to 32 projection.

```text
q = RMSNorm(h)
z = W q + b
beta[g] = sigmoid(z[g])
alpha[g] = 2 sigmoid(z[16 + g])
h_next[g] = beta[g] h[g] + alpha[g] F(q)[g]
```

Group g covers the same 96 contiguous channels for both gates. Every row
reads all 1,536 channels. All weights start at zero. The first 16 biases
start at log(99) and the remaining 16 at zero. The original G16 auxiliary
AdamW group includes all 32 rows. The direct skip gradient is scaled by
beta and the branch gradient by alpha. Both gates differentiate through q.

The [Triton kernels](../../nexttransformer/methods/single_stream_g16_dual/kernels.py)
use a single FP32 gate projection and a fused grouped update. The backward
computes both logit gradients from the same upstream gradient and reduces
all 32 rows into a shared q gradient. [Tests](../../tests/test_single_stream_g16_alpha.py)
check the mapping, initialization, and derivatives against two independent
FP64 projections with nonzero weights.

## Run

Start `dense-single-stream-g16-dual-8k-seed42` from scratch. Preserve the
G16 uniform protocol with seed 42, eight H100s, BF16, FA3, ClimbMix, 2,048
tokens per row, microbatch 8 and eight accumulation rounds. Run 8,000 steps
of the 46,875-step schedule. Keep the 2K checkpoint and the 8K checkpoint
and CORE-22 evaluation. The [proof](../../evidence/costs/single-stream-g16-dual-fast-20261228/single_stream_g16_dual.json)
counts 1,358,073,032 parameters, within 0.345% of the reference FLOP budget.

The [logger](../../launch/train_single_stream_forgetting.py) collects both
gates during scheduled BPB passes. Local alpha and beta JSON files store
1,000-bin histograms, means, standard deviations and extrema per group
and per site. W&B retains the pooled per-site means and 500-bin histograms
for alpha over [0, 2] and beta over [0, 1].

## H100 projection backward

The original 64 by 64 tile with four warps spilled registers for the
32-output projection. On the tested H100 stack the compiler reported
1,340 spills. Reducing the channel tile to 16 while keeping 64 token
rows and four warps removed the spills. At both 257 and 16,384 token rows,
all eight GPUs matched revision `4cb3e52` bit for bit on the output, gates
and gradients of h, q, the branch, projection weights and biases. This
check uses identical inputs and upstream gradients. The training schedule
and modeled FLOP count stay unchanged.
