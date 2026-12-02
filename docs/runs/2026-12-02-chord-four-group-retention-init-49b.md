# Four-group Chord with staggered initial retention

This run repeats the [uniform-retention four-group control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/c040bd15) from seed 42. Initialize the learned retention logit of channel groups 0–3 to logit(0.2), logit(0.4), logit(0.6) and logit(0.8), respectively, in each sublayer that writes velocity. Both velocity-write gains start at 0.5 for every group. Every group uses its original learned, position-conditioned routing and its own 384-dimensional tangent velocity. The ordinary head consumes only position, so the terminal MLP has no trainable retention. This initialization preserves all model parameter shapes and counts.

The native 46,875 updates cover 49.152B tokens with the same ClimbMix stream, seed, batch, validation and CORE cadence. The launch fixture checks the changes against the original four-group model before the first optimizer step.

## Verified production launch

The [fresh online run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/58c270d6) uses implementation `5c50c0be7b46`. Every rank verified the four effective retention values and both 0.5 writes. The eight-GPU comparison against the original four-group initialization found exactly 180 differing bias entries; all remaining parameters and initial logits matched bitwise. Three full-batch optimizer updates and a bounded CORE check (22 tasks, at most 32 examples per task) completed before the launch. The production CORE protocol retains its original full example counts.

The original run ended at its last logged update 2400. The new run uses the same 1,356,231,536 parameters, data manifest, tokenizer and native learning-rate schedule. Its initial validation BPB was 3.16873985 and first training CE was 10.39768459. At the matched early timing points (updates 10, 20 and 30) median elapsed time per update was 2.170 s versus 2.172 s for the uniform control.

## First paired validation

After 250 updates (262,144,000 training tokens), validation BPB was 0.994901 for staggered retention and 0.997027 for uniform retention, a paired difference of -0.002126.
