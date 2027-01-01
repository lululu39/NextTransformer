# Global Delta writes for VelRes-Sum

Compare with [VelRes-Sum](2026-12-31-velres-simple-g16-alpha-sum.md), run `4dea6de6`.
The intervening [terminal projection experiment](2027-01-01-velres-sum-terminal-wv.md)
stopped after 1,500 updates. Its 1K and 1.5K checkpoints were removed as requested.

## Method

The [new preset](../../configs/residual/velres_sum_global_delta.json) retains the
original summed gate inputs, signed G16 reads, G16 retention, positions and final
readout. It replaces the 16 write gates with one token-dependent scalar and uses
a full-width correction. This comparison changes both the write rule and gate
granularity. There is no additional channel scaling or independent terminal
velocity projection. The score is computed independently per token.

```text
u     = alpha * F(q)
h_new = h + u
prior = beta * v
r     = dot(prior, u) / (dot(u, u) + 1e-6)
v_new = prior + eta * (1 - r) * u
```

The inner products sum across all 1,536 channels. The denominator uses the
existing numerical epsilon on the squared L2 norm, including at the first
zero-initialized update. No complement projection is applied. Each of 46
sublayers has 34 outputs ordered as 16 signed read gates, 16 retention gates,
one sigmoid write gate and one scaled sigmoid step. Initial values are 0,
0.5, 0.5 and 0.05. The terminal read keeps 16 outputs. The Triton write
and analytic backward reuse the existing summed boundary. Backward recomputes
the projection in FP32 and includes gradients through the retained velocity,
displacement and denominator. No additional recurrent state or kernel launch
is required. Existing configurations have refreshed source and cost references
only. Their architecture, model hashes and arithmetic budgets are unchanged.

## Validation and run

The [calibration](../../evidence/costs/velres-global-delta-main-20270101/velres_sum_global_delta.json)
reports 1,358,239,213 parameters with a 6,144-wide FFN and +0.44586% training
FLOPs against Dense. The [tests](../../tests/test_velres_sum_global_delta.py)
exercise the first, middle and readout boundaries. Eight-rank comparisons at
257 and 16,384 rows against double precision with BF16 state boundaries gave
minimum cosine 0.9999956 and maximum relative L2 error 0.002937. Initial
logits matched the parent. All 22 CORE tasks passed a 32-item-per-task smoke
test with nonzero branches, followed by eight-rank FSDP backward with finite
gradients. A separate synthetic nine-step full-batch DDP measurement used
the median slowest rank over the last six steps. Global Delta measured
1.820 s/step, 576,173 tokens/s and 34.18% MFU, compared with the parent's
1.824 s/step, 575,020 tokens/s and 34.15% MFU under the same protocol.

Start a fresh segment with seed 42, the same dependency lock, ClimbMix sequence
order, 2,048 context, eight H100s, BF16, FA3, eight sequences per device and
eight accumulation rounds. Keep the parent Muon and auxiliary AdamW recipe,
readout speedup and full 46,875-step LR schedule. Track BPB and gate distributions
every 250 updates, stopping after validation at step 2,000 (2,097,152,000 tokens).
Run the full scheduled CORE-22 evaluation at 8,000 updates and save the
complete continuation state before stopping.
