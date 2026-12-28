# Dual G32 with the full FFN

The [G32 preset](../../configs/residual/single_stream_g32.json) has 32
groups of 48 channels. Each of the 46 attention and FFN sites independently
projects the normalized, full-width token from 1,536 to 64. The first 32
rows give retention via sigmoid, the remainder give write scale via twice
sigmoid. The groups align across the two paths. Zero weights and biases of
log(99) and zero give retention 0.99 and write scale 1 at initialization.

The [shared kernel](../../nexttransformer/methods/single_stream_g64/kernels.py)
specializes the [G64](2026-12-28-single-stream-g64.md) fused write and
pre-norm by group count. Each internal update returns the skip state and
the next normalized input. The last FFN leaves normalization to the readout.
Checks cover both paths against FP64, all 45 normalized handoffs, 22 capped
CORE tasks and an eight-rank FSDP backward. The G64 specialization matched
the original G64 outputs and gradients bitwise on the tested batches.

The [cost audit](../../evidence/costs/single-stream-grouped-20261228/single_stream_g32.json)
gives 1,360,335,496 parameters and +0.6355% versus the shared budget.
G32, [Dual G16](2026-12-28-single-stream-g16-dual.md) and
[R16](2026-12-28-single-stream-lr16.md) all retain 23 layers and FFN 6,144.

Run `dense-single-stream-g32-fast-4k-seed42` from scratch through step
4,000 of the original 46,875-step schedule. Retain BF16, FA3, ClimbMix,
seed 42, eight H100s, context 2,048, microbatch eight, eight accumulation
rounds, and the original auxiliary AdamW group. Keep 2K and 4K checkpoints.
Collect BPB and per-group gate histograms every 250 updates including
step zero. The 8K full CORE evaluation falls beyond this prefix.

The owner stopped this run early. The last logged update was 1,620.
The training and smoke checkpoints were removed at the owner's request.
The logs, curves and evaluation records remain available.
