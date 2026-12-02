# Four-group Chord with staggered initial retention

This run repeats the [uniform-retention four-group control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/c040bd15) from seed 42. Initialize the learned retention logit of channel groups 0–3 to logit(0.2), logit(0.4), logit(0.6) and logit(0.8), respectively, in each sublayer that writes velocity. Both velocity-write gains start at 0.5 for every group. Every group uses its original learned, position-conditioned routing and its own 384-dimensional tangent velocity. The ordinary head consumes only position, so the terminal MLP has no trainable retention. This initialization preserves all model parameter shapes and counts.

The native 46,875 updates cover 49.152B tokens with the same ClimbMix stream, seed, batch, validation and CORE cadence. The launch fixture checks the changes against the original four-group model before the first optimizer step.
