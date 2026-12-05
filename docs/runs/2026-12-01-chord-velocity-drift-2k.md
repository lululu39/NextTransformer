# Direct velocity drift in the Chord position update

The eight-H100 screen compares the [velocity drift run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/0b9e8be6) with the [fixed-zero Chord control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5). Both train from scratch on the same seed-42 ClimbMix stream, with native attention value embeddings and the original 46,875-update schedule. The registered screen ends at step 2,000, with validation every 250 steps and a resumable endpoint checkpoint. Each update processes 1,048,576 tokens in eight accumulation rounds, eight sequences per rank, and 2,048-token context. [Model configuration](https://github.com/lululu39/NextTransformer/blob/85e2166721afe4177bda915368d725830c47de18/configs/residual/chordres_velocity_drift.json)

Each of the 46 sublayers adds its own signed, zero-initialized scalar times the incoming velocity before retracting the position. The six original h-dependent controls, the lookahead read, the normal velocity write and the native auxiliary AdamW group are preserved. The 46 added parameters bring the total to 1,356,230,352. The frozen source revision is de084c599a74. [Fused forward and backward](https://github.com/lululu39/NextTransformer/blob/85e2166721afe4177bda915368d725830c47de18/nexttransformer/methods/chordres_velocity_drift/kernels.py) · [Cost proof](../../evidence/costs/chordres-velocity-drift-v1/chordres_velocity_drift.json)

All eight GPUs compared the fused operator and gradients against a differentiable FP64 definition at zero and nonzero signed drift. The three-update full-batch preflight verified equal initial logits and 443 identical shared parameter tensors, finite backward passes, gradients on the drift parameters and a complete eight-rank checkpoint. The first site always receives zero velocity. The other 45 sites received gradients. The independent production launch started at step zero with validation BPB 3.16874171, first-update LM loss 10.39769365, and gradient norm 0.421289. Each validation records per-site drift coefficients and RMS drift divided by RMS realized displacement on the first evaluation batch sampled every 32 tokens.

## Screen endpoint

| Update | Control BPB | Drift BPB | Drift − control | Median RMS drift / displacement |
|---:|---:|---:|---:|---:|
| 0 | 3.168742 | 3.168742 | +0.000000 | 0.00% |
| 250 | 0.990453 | 0.990153 | -0.000300 | 2.91% |
| 500 | 0.903479 | 0.903201 | -0.000279 | 3.59% |
| 750 | 0.865083 | 0.864958 | -0.000126 | 3.71% |
| 1,000 | 0.845358 | 0.844994 | -0.000365 | 3.65% |
| 1,250 | 0.832232 | 0.832127 | -0.000105 | 3.90% |
| 1,500 | 0.823103 | 0.823814 | +0.000711 | 3.58% |
| 1,750 | 0.816920 | 0.816870 | -0.000050 | 3.47% |
| 2,000 | 0.811408 | 0.811543 | +0.000135 | 3.30% |

At update 2,000, the largest per-sublayer drift RMS relative to the realized displacement was 15.95% at zero-indexed site 3. The median excludes the first attention, which always receives zero velocity. The denominator uses the norm of the change in the stored BF16 position. This is a ratio of magnitudes and is sensitive to cancellation.

The median production step time over 190 common logged updates after update 100 was 2.138 s for drift and 2.128 s for the original control. These measurements come from independent eight-H100 runs. The step-2,000 checkpoint includes all eight ranks and the complete optimizer state. The segment ended at 2,097,152,000 input tokens. The original schedule's first CORE event is at 8,000.

[Paired training and validation metrics](artifacts/chord-velocity-drift-2k-trajectory.csv) · [Endpoint coefficients and ratios for all sublayers](artifacts/chord-velocity-drift-2k-drift_by_site.csv)

![Matched validation BPB and RMS drift by sublayer](artifacts/chord-velocity-drift-2k.png)
