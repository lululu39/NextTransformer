# Independent final velocity projection in VelRes-Sum

The [inverse-depth initialization control](2027-01-01-velres-sum-005-euler.md)
stopped at logged update 620, with its step 500 checkpoint retained. This
new training run starts from scratch. Compare against the [VelRes-Sum
parent](2026-12-31-velres-simple-g16-alpha-sum.md) at the same update.

Only the final 16 signed read gates get a separate velocity projection.
All 46 sublayers keep the original summed gate input, with initial alpha
0.05 and no learned channel scale. The last FFN writes both states before
the readout. With gate inputs x = RMSNorm(h) and m = SoftRMSNorm(v) using
tau 0.05, the terminal logits are

```text
z = s * (W_h x + W_v m) + b
mu = 2 tanh(z/2)
```

The two 16 by 1,536 matrices are independent and zero-initialized. They share
the original readout scale (0.01) and bias (zero). Keep the same signed state
mix and final normalization. Reuse the parent's fused Sum boundary inside the
network and the existing fused HV boundary for the terminal write and read.
The added 24,576 weights use auxiliary AdamW with zero decay and peak LR
0.000848528137423857.

The [preset](../../configs/residual/velres_simple_g16_alpha_sum_readout_wv.json)
has 1,359,324,319 parameters and +0.5670% FLOPs against Dense. Use the same
dependency lock and protocol as run `4dea6de6`, seed 42, 23 layers, FFN 6,144,
ClimbMix order, eight H100s, BF16, FA3, fused CE, context 2,048, microbatch
eight and eight accumulation rounds. Retain the 46,875-step LR schedule.
Stop after 2,000 updates (2,097,152,000 tokens), with BPB every 250 updates
and a complete continuation checkpoint. The first scheduled full CORE is at 8K.

Preflight verified matching parent parameters and initial logits, trainable
terminal W_v, forward and backward against the reference, optimizer ownership
and initial gate histograms. On eight GPUs all 22 CORE tasks were exercised
with 32 examples per task, then FSDP backward verified finite distinct gradients
for the two terminal matrices with nonzero branch outputs.
