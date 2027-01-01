# VelRes-Sum with channel-wise gate mixing and a unit initial step

This joint ablation starts from the [VelRes-Sum configuration](2026-12-31-velres-simple-g16-alpha-sum.md)
of run `4dea6de6`. Start fresh at seed 42 and end the first segment after the 8,000-step
BPB and full CORE-22 evaluations. Save model, optimizer, data and RNG states for continuation
on the unchanged 46,875-update schedule. Leave the paused SimpleHC two-stream run separate.

For each attention or FFN site, compute the same normalized position x and soft-normalized
velocity m as in the parent. The gate input and initial step are the two experimental changes.

```text
x = h / sqrt(mean(h²) + 1e-6)
m = v / sqrt(mean(v²) + 0.05²)
z = scale * W (x + lambda * m) + bias
alpha = 2 sigmoid(z_alpha)
```

Each site has a separate learnable vector lambda of width 1,536, initialized to ones.
The 49 projection rows at a site share that vector. The terminal 16-row read has its
own vector. All step biases start at zero, so alpha starts at 1.0. The direct signed
read retains the original m. The position and velocity writes, G16 gates and final
normalization are unchanged. The first lambda receives zero gradient because its velocity
input is always zero. The 47 vectors add 72,192 parameters in the auxiliary AdamW group
(peak LR 0.000848528137423857, zero decay). This paired change cannot isolate the two effects.

The [preset](../../configs/residual/velres_simple_g16_alpha_sum_lambda.json) retains
23 layers, FFN 6144, ClimbMix, 8 H100s, BF16, FA3, 2,048 context, microbatch 8 and
eight accumulation rounds for 1,048,576 tokens per update. The registered cost is
1,359,371,935 parameters and +0.57014% training FLOPs relative to Dense. The same
dependency lock, optimizer, readout speedup, validation every 250 steps, CORE cap
of 2,048 and 2K checkpoint retention apply. Use the original official CORE protocol.

The Triton gate projection and its weight adjoint form the channel-scaled input in
registers. The input adjoint reduces partial lambda gradients across token tiles.
Eight-rank checks at 257 and 16,384 tokens with 16 and 49 rows had minimum cosine
0.9999964 and maximum relative L2 error 0.002655 across outputs and gradients against
the double-precision reference with BF16 state boundaries. The initial logits matched
the parent with its step bias reset to zero. A 32-example-per-task CORE smoke test,
post-evaluation FSDP backward and nine full-batch synthetic optimizer updates passed.
The median slowest rank after three warmups used 1.853 s per synthetic update
(566,027 tokens/s, 33.62% MFU, 38.89 GiB peak allocated per GPU).
