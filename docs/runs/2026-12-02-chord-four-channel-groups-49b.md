# Four channel groups on the original Chord backbone

Compare four independent 384-channel Chord groups against the [single-group reference](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5). The grouping applies to Chord read, controller, and write. The ordinary 23 × 1536 backbone, FFN 6144, 12 attention VE sites, smear and LM head remain full width. Use the native optimizer and LR schedule, BF16 states, seed 42, ClimbMix stream, and 2,048-token context. Eight H100s train for 46,875 updates of 1,048,576 tokens. The previous [three-position run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/2818a39b) stopped at the owner's request without requesting an additional checkpoint.

The launch gates cover fused outputs and gradients against four independent instances of the native Chord operator, variable-length inference, three full-batch updates and the native CORE evaluator. The formal run starts independently at step zero. Group-wise normalization changes the initial hidden directions relative to the single-group baseline.

[Method](../../nexttransformer/methods/chordres_channel_groups4/) · [Configuration](../../configs/residual/chordres_channel_groups4.json)
