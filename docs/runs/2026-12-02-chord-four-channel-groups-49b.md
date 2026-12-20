# Four channel groups on the original Chord backbone

Compare four independent 384-channel Chord groups against the [single-group reference](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5). The grouping applies to Chord read, controller, and write. The ordinary 23 × 1536 backbone, FFN 6144, 12 attention VE sites, smear and LM head remain full width. Use the native optimizer and LR schedule, BF16 states, seed 42, ClimbMix stream, and 2,048-token context. Eight H100s train for 46,875 updates of 1,048,576 tokens. The previous [three-position run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/2818a39b) stopped at the owner's request without requesting an additional checkpoint.

The launch gates cover fused outputs and gradients against four independent instances of the native Chord operator, variable-length inference, three full-batch updates and the native CORE evaluator. The formal run starts independently at step zero. Group-wise normalization changes the initial hidden directions relative to the single-group baseline.

[Method](https://github.com/lululu39/NextTransformer/tree/85e2166721afe4177bda915368d725830c47de18/nexttransformer/methods/chordres_channel_groups4) · [Configuration](https://github.com/lululu39/NextTransformer/blob/85e2166721afe4177bda915368d725830c47de18/configs/residual/chordres_channel_groups4.json)

## Verified launch

The [fresh online run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/c040bd15) uses implementation `aba3876b9d1e`. All eight H100 ranks verified the grouped read/write outputs and derivatives against four independent parent calls and exercised 30 variable input shapes. The three-step preflight completed the uncapped 22-task CORE suite with the native 2,048-token left crop in 350.7 seconds. The fused whole model's initial logits matched the four-group oracle bitwise. All 169 common backbone tensors match the single-group control. The candidate has 1,356,231,536 parameters, an increase of 1,230 from independent group biases and modulation scales. The previous 3h run last logged update 2,980, retaining its pre-existing checkpoint at 2,500.

Formal training reproduced the unmodified reference schedule, software environment, tokenizer and data manifest. Initial validation was 3.16873985 BPB. The first native training update had CE 10.39768459. Median time across logged updates 10, 20 and 30 was 2.172 s for four channel groups, 2.147 s for one group and 2.486 s for three full positions.

## First validation after training

At 250 updates and 262,144,000 training tokens the four-group model obtained 0.997027 validation BPB, versus 0.990453 with one group, 0.995108 with three full positions, 0.987786 with three full velocities and 1.014167 for official mHC.
