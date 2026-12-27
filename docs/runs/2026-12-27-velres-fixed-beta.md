# VelRes fixed retention at 8,000 updates

Run [β = 1](../../configs/residual/velres_signed_beta1.json) and then
[β = 0](../../configs/residual/velres_signed_beta0.json) after Loop mHC and
before the queued MoE experiment. Compare against the first 8,000 updates
of [signed VelRes](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/bc249029)
with periodic validation BPB 0.8048253233 at step 2,000 and 0.7732696524 at
step 8,000. Its step-8,000 CORE-22 score is 22.6048 on the 100-point scale.

Both controls start from scratch. The first 45 sublayers retain the signed
read, directional gains and per-token write rate η. They omit the 16 β
projection rows and their biases. The final MLP and terminal read are unchanged.

```text
h_next = h + U
v_next = v + η U   (β = 1)
v_next =     η U   (β = 0)
```

The fixed write uses an exact compile-time branch. At β = 0, v still affects
the branch input and the direction of U. At β = 1, η still varies across depth
and tokens. Both controls keep two states and remove learnable group retention.

Each model has 1,356,093,514 parameters. Relative FLOPs versus the anchor are
+0.1664% and +0.1634%, respectively. Keep the 23-layer, width-1,536, FFN-6,144
Dense backbone, seed 42, ClimbMix order, 2,048 context, BF16, FA3, 8 H100s,
8 sequences per rank, 8 accumulation rounds and native Muon and AdamW groups.
Keep the full 46,875-update schedule. After a separate three-step smoke check,
validate every 250 steps on 41,943,040 tokens, preserve the 2,000-step
checkpoint and run full CORE-22 at 8,000 before saving the resumable
endpoint (8,388,608,000 input tokens). These prefixes are for research comparisons.

The budget was extended while [β = 1](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a284ef37)
was active. It will complete its initial 2,000-step segment and resume on the
same W&B run, restoring model, optimizer, RNGs and all eight data streams.
The original run name retains its 2K suffix. The β = 0 run starts fresh for
8,000 steps. Both controls use code revision `86b0de794701c8369bfa657b77653062a3d13062`.
The queued 64,973-step MoE plan follows both controls.

Eight-rank checks covered fused and split gradients at 257 and 16,384 tokens
per rank, initialization and optimizer parity on shared parameters, capped
CORE-22 scoring and a subsequent sharded forward and backward pass.
