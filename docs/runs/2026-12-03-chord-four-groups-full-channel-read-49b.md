# Full-channel conditioning in four-group Chord

Queue a fresh seed-42 run after the [staggered-retention reference](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/58c270d6) completes its 46,875 updates, final evaluations, checkpoint and audit. Both models use four 384-channel position/velocity groups. Only the input to the learned token-dependent control projections grows from the head's 384 channels to all 1,536 channels. The projection receives the concatenated group-normalized positions. Velocity retention starts at 0.2, 0.4, 0.6 and 0.8 and both write gains start at 0.5 in every group.

Train for 46,875 updates (49.152B ClimbMix tokens) with the reference's data order, native optimizer and auxiliary LR, output initialization, BF16 states, VE, smear, 2,048-token context, eight H100 ranks, microbatch 8 and eight gradient-accumulation steps. The parent spherical dynamics, four-group BF16 write kernel, validation metrics and full formal CORE protocol are reused. The candidate has 1,357,489,520 parameters and costs 4.694893 theoretical training GFLOPs per input token. Its retained residual state is 2d. Measured throughput requires training.

The handoff runs an eight-rank preflight on the designated GPUs, including full-width cross-group gradient checks, three full-batch updates and a 22-task CORE smoke check (up to 32 examples per task). Production starts from a new model, optimizer and data cursor, using the full native schedule. The first 250-update validation is paired with the local-controller reference.

[Plugin](../../nexttransformer/methods/chordres_groups4_full_read/) · [Matched configuration](https://github.com/lululu39/NextTransformer/blob/85e2166721afe4177bda915368d725830c47de18/configs/residual/chordres_groups4_full_read.json)
