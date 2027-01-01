# VelRes-Sum with channel scaling at the original step size

The inverse-square-root run `8d742703` reached logged step 860. Its step 500
checkpoint was removed at the owner's request. The logs and validation
scores remain available. The inverse-depth job had not started.

Run the following two independent screens in order, each through step 2,000.

1. [Initial step 0.05](../../configs/residual/velres_simple_g16_alpha_sum_lambda_005.json)
   keeps the learned per-channel velocity scale and uses the original
   VelRes-Sum step bias, `log(0.05 / 1.95)`.
2. [Initial step 1/46](../../configs/residual/velres_simple_g16_alpha_sum_lambda_depth_euler.json)
   keeps the [previous inverse-depth preset](2027-01-01-velres-sum-depth-init.md)
   unchanged.

In each case 46 attention and FFN steps remain token dependent. The final
readout has no step gate. All 47 gate input scales are independent vectors
initialized to ones. The kernel, signed read and momentum update are unchanged.
The earlier `4dea6de6` run used 0.05 without trainable channel scaling.
The new pair isolates step initialization with trainable scaling active.

Both runs use the same dependency lock, BF16, FA3, eight H100s, seed 42,
identical ClimbMix order, 23 layers, FFN width 6,144, sequence length 2,048,
microbatch 8, eight accumulation rounds and the full 46,875-step LR schedule
from the [unit-step run](2027-01-01-velres-sum-lambda-8k.md). Each run processes
2,097,152,000 tokens with validation BPB every 250 updates. The first full
CORE event is beyond this budget. Each preset passed the cost checks at
1,359,371,935 parameters and +0.57014% FLOPs. Eight-GPU checks included gate
histograms, initial parameter equality outside the step bias, all 22 CORE
tasks with 32 examples each, and subsequent FSDP forward and backward.
