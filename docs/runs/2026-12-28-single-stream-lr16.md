# Full-channel rank-16 residual gates

The [R16 preset](../../configs/residual/single_stream_lr16.json) keeps the
23-layer, width-1,536 backbone and 6,144-wide FFN of [Dual G16](2026-12-28-single-stream-g16-dual.md).
Each sublayer has independent retention and write bottlenecks. Their packed
down projection produces two 16-dimensional vectors per token. Each up
projection produces a separate logit for every channel.

Use the original [R64](2026-12-28-single-stream-lr64.md) initialization.
The down weights are uniform within ±1/sqrt(1536). Both up matrices start
at zero. Biases of log(99) and zero yield retention 0.99 and write scale 1.
With G16 the 96 channels of a group share logits. With R16 the logits can
differ within a group. Both maps have linear rank at most 16 before the
sigmoid, but their parameterizations and parameter counts differ.

The [shared kernel](../../nexttransformer/methods/single_stream_lr64/kernels.py)
specializes the bottleneck width at compile time. Rank 16 uses a 32 by 64
training forward tile and a 64 by 64 backward tile. The paired eight-GPU
check matched the previous R64 outputs and gradients bitwise at 257 and
16,384 rows. The current [cost audit](../../evidence/costs/single-stream-low-rank-20261228/single_stream_lr16.json)
counts 1,360,473,864 parameters and a +0.6622% gap to the reference budget.

Start `dense-single-stream-channel-r16-4k-seed42` from scratch for 4,000
updates of the 46,875-step schedule. Preserve seed 42, ClimbMix, BF16,
FA3, eight H100s, context 2,048, microbatch eight, eight accumulation
rounds, and the original auxiliary AdamW group. Save 2K and 4K checkpoints.
Run BPB every 250 updates with alpha and beta histograms over all channels.
The 16 slices in each local report are diagnostic only.
