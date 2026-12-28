# Single-stream Forgetting Residual with a straight-through skip

This [experiment](../../configs/residual/single_stream_forgetting_ste.json)
isolates the direct residual gradient of the [scalar forgetting control](2026-12-27-single-stream-forgetting.md)
(run `3742f5d8`). Each of the 46 sublayers uses

```text
q = RMSNorm(h)
beta = sigmoid(wᵀq + b)
u = branch(q)
y = h + u - (1 - beta) * stop_gradient(h)
```

The [BF16 implementation](../../nexttransformer/methods/single_stream_forgetting_ste/kernels.py)
inherits the original fused forward to preserve its rounding. For upstream
gradient g, the direct h and u contributions are both g. The gate logit
still receives beta (1 - beta) dot(g, h). The shared pre-norm therefore
propagates the branch and gate gradients into h in addition to the direct
skip contribution. The FP32 gate output used for histograms is diagnostic.

## Training

Run `dense-single-stream-forgetting-ste-8k-seed42` from scratch through step
8,000 on the original 46,875-step schedule. Preserve 23 full-attention layers,
width 1,536, FFN 6,144, 12 value embeddings, zero gate weights and log(99)
biases, the frozen native skips and backout, 1,355,881,270 parameters and
all original Muon and AdamW groups. Use seed 42, ClimbMix, BF16, FA3 and
eight H100s with microbatch 8, context 2,048 and eight accumulation rounds.

Use the [same logger](../../launch/train_single_stream_forgetting.py).
Keep the ten-step training cadence, 250-step BPB schedule with 41,943,040
tokens and all 46 gate means and histograms. Preserve the 2K checkpoint,
8K CORE-22 and resumable endpoint. The original run stopped early, so
compare measured results only at common steps.

The [tests](../../tests/test_single_stream_forgetting_ste.py) isolate the
skip derivative and check the full gradient through the shared norm. The
CUDA comparison uses the original gate as a bitwise reference for both
forward outputs and the q, u, weight and bias gradients at fixed inputs.
