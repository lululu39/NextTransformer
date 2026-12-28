# Rank-64 channel gates with Kimi-style projection initialization

This [control](../../configs/residual/single_stream_lr64_kda.json) changes
only the gate projection initialization of [R64](2026-12-28-single-stream-lr64.md).
The public [Kimi Linear implementation](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base/blob/main/modeling_kimi.py#L746)
uses normal initialization for linear weights and the
[released configuration](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base/blob/main/config.json#L259)
sets the standard deviation to 0.02. This experiment applies that rule to
both the down and up matrices of each independent bottleneck after the shared
backbone has initialized.

The retention and write biases stay at log(99) and zero. The corresponding
values 0.99 and 1 are the gates at zero input. Actual gates now vary across
tokens and channels from the first forward. A zero branch output still gives
zero gradient to its write gate on the first backward.

Run `dense-single-stream-channel-r64-kda-init-4k-seed42` from scratch through
4,000 updates of the original 46,875-step schedule. Use the same 23 layers,
width 1,536, FFN 5,888, ClimbMix, seed 42, BF16, FA3, eight H100s, 2,048-token
context, eight sequences per rank and eight accumulation rounds. Retain the
same fused kernels, Muon and AdamW groups, 250-step BPB evaluations, gate
histograms, and 2K and 4K checkpoints. The parent run `8525d1a8` ended early,
so compare it only at common logged steps.
