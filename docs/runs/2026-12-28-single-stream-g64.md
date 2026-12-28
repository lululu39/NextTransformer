# Dual G64 on the calibrated single-stream backbone

The [G64 preset](../../configs/residual/single_stream_g64.json) extends
[Dual G16](2026-12-28-single-stream-g16-dual.md) to 64 groups of 24 channels.
Each attention and FFN site owns one full-input 1,536 to 128 projection.
The first 64 rows predict retention, and the other 64 predict write gates
for the same contiguous groups. Weights start at zero. Retention biases
start at log(99) and write biases at zero.

```text
q = RMSNorm(h)
z = W q + b
beta[g]  = sigmoid(z[g])
alpha[g] = 2 sigmoid(z[64 + g])
y[g] = beta[g] h[g] + alpha[g] F(q)[g]
```

The [implementation](../../nexttransformer/methods/single_stream_g64/__init__.py)
passes both the skip state and its normalized view to the next sublayer.
Following the pre-normalized call pattern in [SimpleHC Fast](../../flash_residuals/modules/simplehc.py),
the [kernel](../../nexttransformer/methods/single_stream_g64/kernels.py) fuses
the group update and next RMSNorm at all 45 internal boundaries. The final
FFN leaves normalization to the native readout. Backward combines the direct
gradient with the next norm's gradient before computing the two gate VJPs.
Tiny debug models use the greatest common divisor of their width and 64 for
the checker's reference path.

Gate matrix products use BF16 tensor cores with FP32 logits and FP32 weight
gradients. The nonlinearities, RMS statistics and bias gradients use FP32.
The fused path preserves the BF16 boundary at y. Tensor-core rounding and
reduction order can differ from the pure PyTorch oracle. At 16,384 rows
on eight H100s the [FP64 checks](../../tests/test_single_stream_g64.py) gave
a minimum cosine above 0.99999 and maximum relative L2 below 0.0037. The
median isolated gate forward and backward with next norm took 376 microseconds
fused and 422 microseconds with separate RMSNorm. End-to-end measurements
also include the attention, FFN, optimizer and communication.

## Run

Keep depth 23 and hidden width 1,536. FFN 6,144 would exceed the anchor by
1.217%. The native FFN slope and 128-wide grid select 6,016. The [cost proof](../../evidence/costs/single-stream-g64-20261228/single_stream_g64.json)
counts 1,355,816,456 parameters and +0.0493% versus the anchor.

Start `dense-single-stream-g64-fast-4k-seed42` from scratch through 4,000
of 46,875 scheduled updates on eight H100s. Retain seed 42, BF16, FA3,
ClimbMix, 2,048 tokens per sequence, eight sequences per rank and eight
accumulations. Keep the G16 AdamW gate group and the native backbone
optimizer. Save the 2K and 4K checkpoints. BPB and both gate distributions
are recorded at step zero and every 250 steps, with 64 per-site histograms
locally and pooled means and histograms on W&B.
