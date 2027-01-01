# Depth-dependent initialization of the VelRes-Sum step

Compare two initial values of the token-dependent step for the [channel-wise VelRes-Sum run](2027-01-01-velres-sum-lambda-8k.md).
The unit-step run (`c2dd066f`) stopped after the last training log at 2,870. Its 2,000 and 2,500
checkpoints and the pinned 2,000 snapshot were removed as requested. Its metrics remain available.

| Order | Preset | Exponent p | Initial step |
| --- | --- | ---: | ---: |
| 1 | [Inverse square root](../../configs/residual/velres_simple_g16_alpha_sum_lambda_depth.json) | 0.5 | 0.147442 |
| 2 | [Inverse depth](../../configs/residual/velres_simple_g16_alpha_sum_lambda_depth_euler.json) | 1 | 0.021739 |

There are two residual writes per layer. For L layers, initialize the last bias in each
49-row projection to `log(a / (2 - a))`, where `a = (2L)^(-p)`. All 46 sites keep learning
their step through the same scaled sigmoid. The 16-row terminal read has no step.
The two presets share the same implementation and all kernels with the unit-step run.
The 47 per-channel velocity scales start at one. No Delta update is used.

Start both runs from scratch on eight H100s with seed 42 and identical ClimbMix order,
BF16, FA3, 2,048 context, eight sequences per rank and eight accumulation rounds.
Use the parent Muon and AdamW recipe and 46,875-step LR schedule. Stop after the
2,000-step BPB and retain a full continuation checkpoint for each run (2,097,152,000
tokens). The periodic validation interval is 250 steps. No full CORE event is scheduled
before step 8,000. The two cost proofs both give 1,359,371,935 parameters, FFN 6,144
and +0.57014% FLOPs relative to Dense.

Preflight checked identical initial parameters outside the step bias, initial logits on
validation inputs, gate histograms, optimizer assignment and graph arithmetic. Both
configurations passed a 32-example-per-task CORE-22 smoke evaluation and subsequent
eight-rank FSDP forward and backward. The environment uses the parent dependency lock.
