# VelRes fixed retention at 8,000 updates

## Matched 8K comparison

[Signed VelRes](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/bc249029)
had lower validation BPB than [fixed β = 1](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a284ef37)
at all 30 checks from step 750 through 8,000. The mean gap over those checks
was 0.001665 BPB. At 8K, signed VelRes reduced BPB by 0.148% relative to β = 1.

| Step | Signed BPB ↓ | Fixed β = 1 BPB ↓ | Fixed minus signed |
|---:|---:|---:|---:|
| 2,000 | 0.804825 | 0.806333 | +0.001507 |
| 4,000 | 0.785594 | 0.787749 | +0.002155 |
| 6,000 | 0.778126 | 0.779676 | +0.001550 |
| 8,000 | 0.773270 | 0.774415 | +0.001146 |

Full CORE-22 at 8K was **22.6048 for signed VelRes and 22.4771 for β = 1**.
Each won 10 tasks and two tied. The average difference was 0.128 points on
the 100-point scale. This single seed supports a small, consistent BPB
advantage for the learned G16 retention scheme. The comparison changes
the whole retention mechanism, including its gate parameters. It does
not isolate grouping, initialization or token dependence individually.

The [33 paired BPB points](../velres/2026-12-27/beta1-bpb.csv) use the same
41,943,040-token validation budget. Deltas use unrounded values. The
[22 task scores](../velres/2026-12-27/beta1-core-8k.csv) include raw and
centered scores and their centered differences in points. The BPB histories
and 8K CORE aggregates match W&B exactly, including the segment boundary.

## Controls

See the [β = 1 preset](../../configs/residual/velres_signed_beta1.json) and
[β = 0 preset](../../configs/residual/velres_signed_beta0.json). Only the
completed β = 1 control is included above.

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
was active. It completed its initial 2,000-step segment and resumed on the
same W&B run, restoring model, optimizer, RNGs and all eight data streams.
The original run name retains its 2K label. The complete 8K checkpoint was verified. The β = 0 run starts fresh for
8,000 steps. Both controls use code revision `86b0de794701c8369bfa657b77653062a3d13062`.
The queued 64,973-step MoE plan follows both controls.

Eight-rank checks covered fused and split gradients at 257 and 16,384 tokens
per rank, initialization and optimizer parity on shared parameters, capped
CORE-22 scoring and a subsequent sharded forward and backward pass.

## Extension to 24,000 updates

After the early stop of [Alternating G16](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/f785d99f),
continue [fixed β = 1](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a284ef37)
from the verified step-8,000 checkpoint on the same pinned revision and W&B
run. Restore the optimizer, RNGs and eight data cursors. Keep the original
46,875-update schedule without restarting warmup. The extension adds 16,000
updates for a cumulative 25,165,824,000 input tokens. Compare periodic BPB and
the additional full CORE-22 scores at 16K and 24K to the matching signed
VelRes steps. Keep the 8K snapshot and save the 24K endpoint. The existing
β = 0 screen and MoE plan follow this extension.

The extension ended early at logged update 8,600 by request. The last
complete checkpoint was 8,500. The paired 8K results above are unchanged.
The [single-gain experiments](2026-12-27-velres-unsplit.md) follow this run.
