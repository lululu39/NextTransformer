# Three tangent velocities from rest

Compare one position and three tangent velocities with the completed six-control [single-velocity reference](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5). Each site learns one lookahead, two position gains, three routing scores and one independent retention and pair of velocity-write gains per stream. Routing scores start uniform. The three retentions start at 0.2, 0.5 and 0.9. Every velocity write gain starts at 0.5. The final MLP omits velocity writes.

The protocol retains seed 42, native zero branch initialization, input smear, 12 attention VE sites, 23 blocks of width 1536 with FFN 6144, sequence length 2048, BF16 states, native auxiliary LR, and the original 46,875-update ClimbMix schedule. The bounded research segment covers 2,000 updates. Sample all three pairwise velocity cosines on nonzero incoming states, the average routing weights, native BPB and throughput. The previous lookahead-anchor run was stopped at the owner's request and has a complete recovery checkpoint at 15,500.

[Method and reference](https://github.com/lululu39/NextTransformer/tree/85e2166721afe4177bda915368d725830c47de18/nexttransformer/methods/chordres_three_velocity) · [GPU oracle](https://github.com/lululu39/NextTransformer/blob/85e2166721afe4177bda915368d725830c47de18/tests/test_chordres_three_velocity.py) · [Eight-GPU comparison config](https://github.com/lululu39/NextTransformer/blob/85e2166721afe4177bda915368d725830c47de18/configs/residual/chordres_three_velocity.json)

## Verified training start

The [fresh online run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/70c7adeb) uses implementation `60eb7d43b762`. All eight H100s passed independent FP64 gradient comparisons and three native full-batch training updates. The single-stream control and candidate have 169 bitwise-identical common backbone tensors and matching initial logits. The candidate adds 626,958 parameters and has 1,046,696 trainable Chord controls. All controls use the native auxiliary optimizer.

The production run reproduced initial BPB 3.16874171, first training CE 10.39769365 and first gradient norm 0.42128938. At update 30, training CE was 5.776286. Median elapsed update time among logged updates 10, 20 and 30 was 2.552 s, versus 2.147 s at those same updates of the single-velocity control. This is an early full-training measurement on the same eight GPUs.

## Full-budget continuation

The owner extended this run to **46,875 total updates (49.152B tokens)** during its first training segment. That segment already uses the full native learning-rate schedule starting at step zero. The continuation is armed to pick up the complete eight-rank checkpoint at update 2,000, retain a copy of that endpoint and restore the model, sharded optimizer, per-rank data cursor and RNG. It uses the same [online run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/70c7adeb), output directory, frozen implementation and model configuration. The next segment removes the 2,000-update exit and follows the original validation, CORE and checkpoint cadence through the final audit.

## CORE evaluation repair and owner pause

The run reached update 8,000 and recorded validation BPB 0.77794391. The first HellaSwag evaluation stopped when the fixed-shape compiled coefficient transform reached its eight-graph recompilation limit on different prompt lengths. Two automatic retries from update 7,500 encountered the same exception. The native trainer runs scheduled evaluations before saving the rolling checkpoint, leaving 7,500 as the latest recoverable update.

The inference transform now compiles the same pointwise coefficient formula with a dynamic token-row dimension and static control widths (six and fifteen). Gradient-enabled training retains the fixed-shape implementation. Each of eight H100s passed a 30-shape coefficient comparison plus the original gradient oracle. On eight distinct 4 × 127 token inputs with the trained checkpoint, all 4,064 positions had bitwise-identical full logits between the previous and repaired execution.

A separate read-only eight-GPU evaluation of the step-7,500 checkpoint completed all 22 official CORE tasks with the registered 2,048-token left crop in 471.8 seconds; CORE ×100 was 20.234. This diagnostic is kept outside the training metrics. The owner paused training after the repair. A future continuation from 7,500 uses the same W&B ID and frozen training source, with the repaired coefficient transform scoped to CORE evaluation.
