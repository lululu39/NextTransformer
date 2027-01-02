# DeltaRead-G1-EMA, 2K Dense prefix

[Run 87f9edd1](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/87f9edd1) ·
[Revision 4502ece](https://github.com/lululu39/NextTransformer/tree/4502ece5e4cb0af2636d486ba9b409bb49540b2c) ·
[Plugin](../../nexttransformer/methods/delta_read_g1_ema/) ·
[Preset](../../configs/residual/delta_read_g1_ema.json) ·
[Tests](../../tests/test_delta_read_g1_ema.py)

One independent run from scratch with the [Free Delta Read](2027-01-02-free-delta-read-g16.md)
training recipe. The previous Free run stopped by request at logged step 2,240.
No additional checkpoint was created at interruption. Pre-existing 2K metrics
supply the matched reference.

## Architecture

For each token, memory starts at zero. Each attention and FFN owns two
independent affine maps from 3,072 inputs to a scalar. Their weights start at
zero. Biases 0 and ln(3) give initial lambda 0.5 and beta 0.75.

```text
lambda = sigmoid(Linear_lambda([RMSNorm(h), m]))
p      = m dot(h,m) / (dot(m,m) + 1e-6)
q      = RMSNorm(h - lambda p)
beta   = sigmoid(Linear_beta([q, m]))
m_next = beta m + (1 - beta) q
h_next = h + F(q)
```

The first read skips the projection and writes m_next = q. The final readout
uses the standard final normalization and vocabulary head on h only. There
are no separate write-rate, signed read, step-size or modulation parameters.
All attention output and MLP down projections start at zero. The two linear
maps see raw m. The beta map and EMA consume the same BF16 q as the branch.
The gate input norm has epsilon 1e-6, and the query preserves the previous
squared RMS floor of 1e-12. At the first site both reuse one squared-norm
reduction. All inner products accumulate in FP32.

The Triton boundary folds the previous residual addition into the next read.
A single program per token handles both gates, the full-width projection, query
normalization and memory update. It never materializes the concatenated gate
inputs. The backward differentiates through beta's dependence on q, the
memory update, and both arguments of the projection. Only the last residual
addition is standalone.

## Checks and budget

The [numerical checks](../velres/2027-01-02/g1-ema-kernel.csv) on eight H100s
covered initial, intermediate and final positions, a memory-only backward and
a beta-only loss. In the latter, lambda weights get nonzero gradients through q.
The worst relative L2 errors against the double reference including BF16 state
boundaries were 0.000085 forward and 0.002394 backward. The lowest backward
cosine was 0.9999971. Initial backbone tensors matched Free exactly. Capped
CORE-22 and a subsequent eight-rank FSDP backward passed. The [step-zero
diagnostics](../velres/2027-01-02/g1-ema-step0.csv) cover the first
1,048,576 real training positions using a separate data cursor. The global
gradient norm was 0.4213. Removing the initial step size of 0.05 increased the
46 output gradient norms by about 20 times at initialization.

The benchmark used nine synthetic DDP updates per model on the same eight H100s,
excluding three startup updates. G1 measured 1.7203 s per step, 609.5K tokens/s,
36.05% theoretical MFU and 36.48 GiB peak allocated. Free measured 1.8580 s,
564.4K tokens/s, 33.52% and 38.89 GiB. These are short benchmark timings.

Formal admission was +0.141% against the Dense FLOP reference. The 46 sites
add 282,716 parameters for a total of 1,356,093,284. Use the pinned dependency
lock, BF16, FA3, fused loss, seed 42, ClimbMix, 2,048-token rows, 8 GPUs,
8 rows per microbatch, 8 accumulation rounds, the original Muon and AdamW groups
and 40-step LR warmup. All 184 gate tensors belong to auxiliary AdamW.
The trainer uses the 46,875-step LR schedule with a segment boundary after the
2,000th update, validation and resumable checkpoint at 2,097,152,000 tokens.
There is no scheduled CORE before 8K.

## Logging

At each 250-step validation the original BPB pass collects per-site lambda
and beta distributions, mean incoming and outgoing memory RMS, cosine of h
and m, and cosine of q and normalized h. The first incoming m is zero, so
its cosine is undefined and omitted. At logged train steps the per-gate
gradient norm is the L2 norm of its weight and bias gradients combined
after accumulation and DDP averaging, before the optimizer step. The two
first-site gates and final FFN beta have zero task gradient by construction.
All 89 remaining gates had nonzero gradients at step 10.

Input cosines use 12,288 matched positions of 192 validation sequences,
with one attention or FFN per lag unit. The comparison panels use Free and
VelRes-Sum BPB at identical steps. Free has input cosines at 500, 1K and 2K.
The original Sum 500 and 1K weights were pruned. Its 2K cosines are available.

## Full schedule continuation

The 2,000-update prefix was already running when the full 46,875-update
budget was requested. A continuation is registered for the same
[W&B run 87f9edd1](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/87f9edd1).
Its name retains the original 2K suffix. The first segment loaded its stop
point at startup, so it saves and exits at 2K. The next segment uses the
completed 2K model and eight optimizer, RNG and data shards. The first
continued update is 2,001 at the original LR multiplier of 1. The two
segments together target 49,152,000,000 training tokens.

The queue uses the original frozen revision 4502ece5e4cb0af2636d486ba9b409bb49540b2c,
dependency lock, output directory, data, optimizer, activation precision,
readout acceleration and evaluation protocol. The launcher and resume path
are the only command changes. The continuation has no additional time limit
or performance-based stopping rule. A manual stop of the prefix cancels
the queued handoff. CLI and schedule checks, cancellation and predecessor
guards passed before registration. This entry records the queue, before the
2K checkpoint exists.

## Owner-requested stop on January 2

The final scheduled validation before interruption was step 12,000 (BPB
0.7857970). The last logged training update was 12,010. The run stopped
without another checkpoint. At the owner's request, the 2K prefix copy
and the 5K, 10K, 11.5K and 12K checkpoints were deleted. Training logs,
validation results, gate distributions and the W&B history remain available.
The eight GPUs returned to the [two-stream SimpleHC baseline](2026-12-27-simplehc-two-stream.md).
