# VelRes readout experiments at 8K

Run the [A+B continuation](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/2833bfe6) first, then the fresh [B-only control](../../configs/residual/velres_b.json). Both stop after validation, full CORE-22 and the complete checkpoint at step 8,000. A alone stays at 2,000 updates.

| Arm | Velocity write | Terminal readout | Segment | Target tokens |
|---|---|---|---|---:|
| [A+B](../../configs/residual/velres_ab.json) | Four-band G16 with learned soft projection | Signed token-dependent gamma | 2,001–8,000 | 8,388,608,000 |
| [B only](../../nexttransformer/methods/velres_b/) | Original four-band G16 | Signed token-dependent gamma | 1–8,000 | 8,388,608,000 |

Resume A+B on [its pinned revision](https://github.com/lululu39/NextTransformer/tree/3c8774dd2dd794f3812514bad41325e16085773c), using its original tracking ID, weights, optimizer moments, RNG and all eight stream cursors. The matched 2K periodic BPB was 0.805131 for A+B, 0.805297 for A and 0.805479 for VelRes. Preserve both A+B and B-only 2K snapshots before rolling checkpoint pruning.

B only inherits [VelRes](../../nexttransformer/methods/memres_g16_momentum/README.md). The first 45 sites use the unprojected additive write. The final MLP reads velocity and writes only the position. The fourth terminal control row predicts gamma from each token's full input position, reusing the control projection's RMS factor. Its weight row and bias start at zero and its modulation scale starts at 0.01. All three use the auxiliary AdamW group. Add gamma times the incoming velocity before the existing final RMSNorm. There is no extra normalization. The model has 1,357,200,154 parameters and a theoretical training FLOPs gap of +0.2914% relative to the shared anchor.

Hold seed 42, the full 46,875-step Muon and AdamW schedule, BF16, FA3, ClimbMix order, all 12 attention value tables, 23 blocks, width 1,536 and FFN width 6,144 fixed. Use 8 ranks with 8 sequences of 2,048 tokens per rank and 8 accumulation rounds. Preserve validation every 250 updates. B only has a separate untracked three-update smoke check before fresh training.

Compare B only with [VelRes at 8K](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a1023078) for the effect of the extra readout. Compare A+B with B only for the effect of projection with the same readout. The matched A and A+B checkpoints at 2K retain the short-budget contrast described in the [projection note](2026-12-24-velres-projection.md).
