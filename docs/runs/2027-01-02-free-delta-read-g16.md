# Free G16 Delta Read

[New run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/92777d98) ·
[Training source](https://github.com/lululu39/NextTransformer/tree/e51b9ae5dec44ae15533f8cab99a22a55730491d) ·
[Configuration](../../configs/residual/free_delta_read_g16.json) ·
[Plugin](../../nexttransformer/methods/free_delta_read_g16/) ·
[Triton](../../nexttransformer/methods/delta_read_g16/kernels.py)

The [coupled version](2027-01-02-soft-delta-read-g16.md) stopped by request
after logged step 660. The complete step-500 checkpoint was analyzed before
deletion. The run history and metrics were retained.

## What the old model learned

On the same 192 packed validation sequences and 12,288 sampled positions as
the input-cosine study, mean beta was 0.7584, mean lambda was 0.5516 and
the mean of lambda / beta was 0.7019. Only 0.046% of token-group observations
exceeded 0.95 for this ratio. Mean cosine between the actual read and the
incoming h was 0.9556. Lambda averaged 0.6421 at writes 1–16, 0.6704 at
17–32 and 0.3123 at 33–46. These averages include the first site where
memory is zero. The first site's state-memory cosines are set to zero there.
The sample does not show widespread saturation of the multiplicative limit.
Removing the coupling also changes the gradient and the initial projection
strength. [Per-sublayer measurements](../velres/2027-01-02/coupled-500.csv).

The step-500 validation BPB was 0.897804 for the coupled version, 0.905678
for hard projection and 0.893193 for VelRes-Sum. Signed input cosine at lags
1, 2, 4 and 8 was 0.93320, 0.92332, 0.88487 and 0.81852 for coupled.
Replaying the checkpoint matched the logged values to within 2e-6.

## New run

The new config changes the projection coefficient to sigmoid(z_lambda) per
token and per group. It can exceed beta. Retain the common 49-row projection,
zero gate matrices, scale 0.01, initial beta = eta = lambda = 0.5 and alpha =
0.05. Initial memory and all branch output matrices including attention 1 are
zero. The 16 local projections, global RMSNorm, update using the actual q,
and independent terminal signed read are unchanged. The fused kernel selects
the formula at compile time. A read-only gradient test checks zero direct
gradient into the beta rows and nonzero gradient into the lambda rows.

Use one fresh 46,875-step schedule (49.152B tokens), original seed 42, Dense
1,536-wide 23-layer network with FFN 6,144, ClimbMix order, native Muon and
AdamW groups, BF16, FA3, fused loss, no offload or time limit, eight H100s,
eight 2,048-token rows per GPU and eight accumulation rounds. The official cost
proof is +0.5774% with 1,359,299,743 parameters. The frozen former source and
proof remain available at their own revision.

Log actual lambda distributions for all 46 writes at every scheduled BPB
event. Keep the lag checks at steps 500, 1,000 and 2,000. The current model
uses the existing soft metric prefix. Coupled, hard and Sum references appear
where available, including the extra coupled step-500 measurements above.
No missing checkpoint is replaced by a different step.

## Verification

Eight H100s passed admission and the initialized state comparison, including
all 46 zero-initialized branch outputs and the independent signed final read.
A capped 22-task CORE run was followed by a sharded backward on all eight GPUs.
The 192-row lag test exercised the same positions as the original diagnostic,
with 12,288 sampled positions. The [Triton comparisons](../velres/2027-01-02/free-delta-kernel.csv)
used a double-precision reference with BF16 state boundaries. Across 257-row
and 16,384-row cases the worst relative L2 errors were 0.000043 forward and
0.002704 backward. The minimum backward cosine was 0.9999963. The independent
read also passed a direct lambda > beta test. Hard and coupled regressions passed.

On the [first full training batch](../velres/2027-01-02/free-delta-step0.csv),
the smallest projected RMS before normalization was 0.49967. All 46 output
projection gradients were finite and nonzero. The global gradient norm was
0.407979. Synthetic DDP timing on the same eight GPUs used nine steps per method,
dropping the first three. Free measured 1.8603 seconds per update, 563.6K tokens/s,
33.48% MFU and 38.89 GiB allocated after warmup. The matching Sum reference
measured 1.8257 seconds and 34.11%. The earlier coupled benchmark measured
1.8620 seconds and 33.45% in a separate session on this node. This record
covers launch, with long-run results pending.
