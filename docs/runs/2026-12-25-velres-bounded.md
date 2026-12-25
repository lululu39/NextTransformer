# VelRes with bounded directional steps

The [full Dense preset](../../configs/residual/velres_bounded.json) keeps the [soft velocity read](2026-12-25-velres-soft-v.md) with τ = 0.05, equal initial read weights and the same post-MLP prediction gate. The [previous run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/92439695) stopped at the owner's request, with its last recorded update at 350. Train the new method from scratch.

## Directional update

The two full-channel projections of h now predict bounded step sizes. The read logit, write rate and four-band G16 retention are unchanged.

```text
s_parallel = 2 sigmoid(z_parallel)
s_perp     = 2 sigmoid(z_perp)
U          = s_parallel F_parallel + s_perp F_perp
h_next     = h + U
v_next[g]  = beta[g] v[g] + eta U[g]
```

Each step logit starts at log(0.05 / 1.95) with a zero projection, giving a gain of 0.05 and a logit derivative of 0.04875. The displacement has norm at most twice the branch norm before state rounding. This bound applies to the displacement, independently of the incoming residual norm. The last MLP still writes only h and the prediction head reads the updated h and incoming v.

## Implementation and verification

The [read kernel](../../nexttransformer/methods/memres_g16_momentum/kernels.py) evaluates both gains while forming the other coefficients. The [fused backward](../../nexttransformer/methods/memres_g16_momentum/fused_backward.py) uses the cached FP32 gain s to compute s (1 − s / 2). At width 1,536 the 20-row backward reloads h for the last projection derivative to reduce the live register footprint. [Tests](../../tests/test_velres.py) cover initialization, extreme logits, zero and small velocities, both gradients and the displacement bound.

On eight H100s at 16,384 tokens per rank, the median CUDA Graph time for one G16 site with an elementwise surrogate branch, including backward, was 976 µs for separate gradients, 852 µs before the reload optimization and 812 µs with it. Outputs and gradients matched bitwise for the bounded implementations. Model validation exercised the 22 CORE scorers on up to 32 examples per task, followed by an FSDP backward.

Keep all 1,357,200,154 parameters, seed 42, BF16, FA3, ClimbMix order, 23 layers, width 1,536, FFN 6,144 and 12 attention value tables. The [cost audit](../../evidence/costs/velres-bounded-20261225/velres_bounded.json) places the model within 1% of the anchor. Use eight ranks with eight microbatches of eight 2,048-token sequences each. Keep the original Muon and AdamW schedule, including 40 warmup updates. After a three-update startup check, train for 46,875 updates over 49.152B tokens with the original BPB, checkpoint and CORE-22 schedule.
