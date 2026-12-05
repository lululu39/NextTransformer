# Correct the Chord position from the branch lookahead

The [new run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/6c82dd35) starts from scratch with seed 42 and fixed zero initial velocity. The [full zero-velocity Chord](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5) supplies the comparison curve. Keep the original six h-conditioned controls, learned lookahead μ, attention VE, and native optimizer and learning-rate schedule through update 46,875. This screening segment ends after validation and checkpointing at update 2,000 (2,097,152,000 tokens).

The existing fused read supplies one normalized lookahead tensor p to both the branch and the position write. Each attention or MLP sublayer adds the ordinary directionally scaled soft force to p and retracts to unit RMS. Velocity continues to use its usual retention and split write from the actual displacement h_next − h. Both sides of the comparison contain 1,356,230,306 parameters and have the same registered theoretical FLOPs per token. [Model and reference equations](https://github.com/lululu39/NextTransformer/blob/85e2166721afe4177bda915368d725830c47de18/nexttransformer/methods/chordres_lookahead_anchor/README.md) · [Fused forward and backward](https://github.com/lululu39/NextTransformer/blob/85e2166721afe4177bda915368d725830c47de18/nexttransformer/methods/chordres_lookahead_anchor/kernels.py)

All eight ranks verified the fused operator and gradients against a separate differentiable FP64 definition and checked the parent forward when p equals h. A three-update production-shape preflight included finite backward passes and a complete eight-rank checkpoint. All 443 named parameter tensors and the initial logits matched the reference. The formal production launch at revision 39d99df158cb was admitted with zero findings and started with validation BPB 3.16874171. The first production training CE was 10.39769365 with gradient norm 0.421289.

At each scheduled validation the first rank-zero minibatch samples every 32nd token. Each sublayer reports RMS(p − h), RMS(h_next − p), RMS(h_next − h), and the fraction of sampled tokens whose new position is strictly closer in Euclidean distance to p than to h. These statistics describe the model trained with the new write origin.

## Full-budget continuation

The owner extended this run to 46,875 updates (49.152B input tokens) on the original schedule. The 2,000-update boundary remains a saved screening checkpoint. The continuation is configured to restore that full eight-rank checkpoint, keep the same W&B ID, and complete the six scheduled CORE-22 evaluations and final independent BPB. The owner decides any performance-based early stop.

The personal W&B workspace places the run's 193 layer and control diagnostics in the collapsed run_specific section. The ongoing run retains its metric keys across both segments. New Chord runs publish these diagnostics under the run_specific prefix, leaving validation BPB, input-token count, duration and the smoke flag in the validation section.

## Screen endpoint

| Update | Standard Chord BPB | Independent drift BPB | Lookahead anchor BPB | Anchor − Standard |
|---|---:|---:|---:|---:|
| 0 | 3.168742 | 3.168742 | 3.168742 | +0.000000 |
| 250 | 0.990453 | 0.990153 | 0.996298 | +0.005845 |
| 500 | 0.903479 | 0.903201 | 0.907547 | +0.004067 |
| 750 | 0.865083 | 0.864958 | 0.867462 | +0.002379 |
| 1000 | 0.845358 | 0.844994 | 0.847602 | +0.002244 |
| 1250 | 0.832232 | 0.832127 | 0.834422 | +0.002190 |
| 1500 | 0.823103 | 0.823814 | 0.825300 | +0.002197 |
| 1750 | 0.816920 | 0.816870 | 0.819371 | +0.002450 |
| 2000 | 0.811408 | 0.811543 | 0.813242 | +0.001834 |

Median seconds per update over the common logged points after update 100 were 2.165 for the anchor and 2.128 for the parent control. The step-2,000 checkpoint contains all eight rank shards. The original schedule first evaluates CORE at 8,000 updates.

[Training and validation intervals](artifacts/chord-lookahead-anchor-2k-trajectory.csv) · [Per-site offset, correction, total displacement and closer-point fraction](artifacts/chord-lookahead-anchor-2k-geometry.csv)

## Verified continuation past update 2,000

All eight ranks restored the complete step-2,000 checkpoint under the original model, optimizer, data stream, software and evaluation settings. The same online run recorded update 2,010 at 2,107,637,760 cumulative input tokens. The continuation targets update 46,875. Validation BPB at the handoff was 0.81324228, versus 0.81140833 for the fixed-zero Chord control.
