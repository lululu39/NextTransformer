# VelRes fixed retention at 2,000 updates

Run [β = 1](../../configs/residual/velres_signed_beta1.json) and then
[β = 0](../../configs/residual/velres_signed_beta0.json) after Loop mHC and
before the queued MoE experiment. Compare against the first 2,000 updates
of [signed VelRes](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/bc249029)
with periodic validation BPB 0.8048253233 at step 2,000.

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
validate every 250 steps on 41,943,040 tokens and save a resumable training
segment at step 2,000 (2,097,152,000 input tokens). Scheduled CORE starts at
8,000. These prefixes are for research comparisons.

Eight-rank checks covered fused and split gradients at 257 and 16,384 tokens
per rank, initialization and optimizer parity on shared parameters, capped
CORE-22 scoring and a subsequent sharded forward and backward pass.
