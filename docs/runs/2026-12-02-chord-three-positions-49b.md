# Three positions and one velocity on the full native schedule

Train the [three-position Chord](https://github.com/lululu39/NextTransformer/tree/85e2166721afe4177bda915368d725830c47de18/nexttransformer/methods/chordres_three_position) from seed 42 on the six-control Chord backbone. Each token carries three spherical positions and one centroid-tangent velocity. The branch reads only the routed position. Initialize identical positions, one rotating read preference per sublayer, unit writes and zero velocity. Keep the original input smear, twelve attention VE sites, native zero branch output projections, optimizer, 23 × 1536 shell with FFN 6144, 2,048-token context and ClimbMix order. The run covers 46,875 updates with 1,048,576 input tokens per update. The 2,000-update point is a regular validation with no segment stop.

Launch depends on the eight-rank GPU derivative tests, three full-batch optimizer updates, and all 22 CORE tasks with the production left crop of 2,048 on the smoke weights. Formal training starts from scratch. The two comparisons are the [single-velocity control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5) and the [paused three-velocity run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/70c7adeb).

## Verified launch

The [live run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/2818a39b) starts at step zero on the full 46,875-update schedule using implementation `3422bc4367ab`. Its 169 common backbone tensors and initial logits matched the single-velocity reference bitwise. The model has 1,356,371,848 parameters, an increase of 141,542 over the single-velocity control. All eight H100s passed FP64 gradient comparisons for both fused boundaries and variable-length control checks for both ordinary and terminal sublayers. Three full-batch preflight updates completed, followed by all 22 uncapped CORE tasks in 482.1 seconds with a 2,048-token left crop. CORE used the three-step preflight weights.

The production run reached update 30 and reproduced initial validation BPB 3.16874171 and first training CE 10.39769365. Median step time at updates 10, 20 and 30 was 2.486 s for three positions, 2.552 s for three velocities and 2.147 s for the single-velocity reference.

## First paired validation

At update 250 (262,144,000 training tokens), validation BPB was 0.995108 for 3h + 1v, 0.987786 for 1h + 3v, 0.990453 for 1h + 1v, and 1.014167 for the official four-stream mHC. The position-pair cosines averaged 0.99910, 0.99811, and 0.99954 on the rank-zero sample across 46 sublayers.
