# Group-local Delta writes in VelRes-Sum

[Preset](../../configs/residual/velres_sum_group_delta.json) ·
[Source](../../nexttransformer/methods/velres_sum_group_delta/) ·
[Fused kernels](../../nexttransformer/methods/velres_simple_g16_alpha_sum/kernels.py)

The comparator is [VelRes-Sum](2026-12-31-velres-simple-g16-alpha-sum.md)
(`4dea6de6`). The preceding [Global Delta](2027-01-01-velres-global-delta.md)
run (`fb482166`) stopped at logged step 550. Its step 500 checkpoint was
deleted by request and the metrics were retained.

## Change under test

Each attention and FFN sublayer still predicts 49 controls from one full-width
projection of the normalized position plus soft-normalized velocity. The three
16-row families are signed read, retention and write. Alpha is a scalar shared
across groups and initialized to 0.05. Retention and write start at 0.5.
The signed read starts at zero. Channel scaling and a separate terminal
velocity projection are absent, as in the comparator.

Only the velocity update changes. For each token, divide the 1,536 channels
into 16 fixed groups of width 96. Given the previous velocity v, the original
step u = alpha F(q), and gates beta and eta, compute for each group g

```text
prior_g = beta_g * v_g
r_g = dot(prior_g, u_g) / (dot(u_g, u_g) + 1e-6)
v_next_g = prior_g + eta_g * (1 - r_g) * u_g
```

Keep h_next = h + u. Apply the same update at the terminal FFN before the
independent final 16-row signed read. In both the forward kernel and its
analytic backward, reduce over the active 96 features in FP32. Recompute
the projection for backward. Differentiate the full ratio, including its
denominator. Reuse the existing boundary with no extra recurrent state,
saved activation tensor or kernel launch.

## Verification and schedule

The [cost audit](../../evidence/costs/velres-group-delta-main-20270101/velres_sum_group_delta.json)
counts 1,359,299,743 parameters, identical to VelRes-Sum. Training FLOPs per
token are 0.5823% above Dense and 0.0182% above the comparator. Recalibrating
existing methods on the updated shared code changed only their source hashes
and cost-record paths. The existing run worktrees remain frozen.

On eight H100s the initial parameters and logits matched the parent exactly.
FP64 checks with BF16 state boundaries covered initial, middle and terminal
sites, small and zero steps, and 257 and 16,384 rows. The maximum relative
L2 error was 0.005059 and minimum cosine was 0.9999924. A capped 22-task
CORE smoke check and the subsequent eight-rank FSDP backward passed with
nonzero write gradients for all 16 groups of the final FFN.

Start from scratch at seed 42 with the same dependency lock, ClimbMix
order, 23 layers, FFN width 6,144, BF16, FA3, fused readout CE, context
2,048, microbatch 8, eight accumulation rounds per rank and eight H100s.
Keep the full 46,875-step training schedule and optimizer groups. Stop
after 8,000 updates, 8,388,608,000 tokens, validation BPB every 250 steps
and the first scheduled full CORE-22 at the same 2,048-token cap. Save
a complete continuation checkpoint.

The paired synthetic training check used one eight-rank allocation, the same
random batches and optimizer recipe, and nine updates per method. Discard
the first three and take the median slowest-rank time of the remaining six.

| Method | Seconds per update | Tokens per second | MFU | Peak GiB per GPU |
| --- | ---: | ---: | ---: | ---: |
| VelRes-Sum | 1.8222 | 575,440 | 34.17% | 38.89 |
| Group Delta | 1.8309 | 572,703 | 34.02% | 38.89 |
