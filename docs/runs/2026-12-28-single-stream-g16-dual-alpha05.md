# Single-stream Dual G16 with initial write 0.05

[Preset](../../configs/residual/single_stream_g16_dual_alpha05.json) ·
[Initializer](../../nexttransformer/methods/single_stream_g16_dual_alpha05/__init__.py) ·
[Cost proof](../../evidence/costs/single-stream-g16-dual-alpha05-20261228/single_stream_g16_dual_alpha05.json)

This paired test changes the initial value of the 16 existing write gates
in [Dual G16 Fast](2026-12-28-single-stream-g16-dual.md), run `89c1059a`.
At each of the 46 sublayers the last 16 biases of the 32-row projection
start at log(0.05/1.95), giving alpha = 2 sigmoid(bias) = 0.05.
All other parameters are initialized identically. The projection weights
are zero and the initial retention is 0.99. Each gate sees the full
normalized input and controls one contiguous group of 96 channels.

The update remains h' = beta * h + alpha * F(q). There is one state
and no extra scalar. The original Triton kernel, 1,358,073,032 parameters,
23 layers, FFN 6,144 and cost (+0.3449% vs Dense) are unchanged.
Eight-rank checks covered the 736 changed biases, paired initial logits,
optimizer ownership, all gate distributions, capped CORE-22 and subsequent
FSDP backward.

Use `dense-single-stream-g16-dual-alpha05-fast-4k-seed42` from scratch
through step 4,000 of the original 46,875-step schedule, matching the
parent's observed prefix. Keep seed 42, ClimbMix order, BF16, FA3, 2,048
context, 8 H100s and 1,048,576 tokens per update. Retain the 2K and 4K
checkpoints. Log both gate distributions during scheduled BPB evaluation.
