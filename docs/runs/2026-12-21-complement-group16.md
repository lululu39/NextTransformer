# Complement with grouped retention

[Plugin](https://github.com/lululu39/NextTransformer/tree/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement_group16) · [Configuration](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_complement_group16.json) · [Fused write](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement/kernels.py) · [Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_flat_complement.py) · [Cost audit](../../evidence/costs/chord-flat-complement-group16/chordres_flat_complement_group16.json)

## Comparison

Does grouped forgetting help [Complement](2026-12-20-flat-complement.md) when the write still uses a single learned projection of the entire memory candidate? Split the incoming memory m into 16 contiguous groups of 96 channels. Each group predicts its retention from the full position h. Retain the two original full-width directional splits and the two memory write gains.

    b_g = β_g m_g
    x = h + U
    c = concatenate(b_1, …, b_16) + γ∥ U∥ + γ⊥ U⊥
    m_next = c − λ proj_x(c)

All 16 retention rates and λ start at 0.5. The initial memory is zero. The read keeps Complement's original seven control rows and appends 15 retention logits. The final FFN still reads three position controls and writes only the position. The method adds 1,037,475 trainable parameters to Complement and keeps one D-vector of extra persistent state per token.

At 2K, the [scalar control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/7fa2ab7c) reached 0.809488 validation BPB. Comparisons with [Delta-Group16](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/31be0805) (0.808046) and [Group16-Add](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/d551a39d) (0.808863) also change the write rule.

## Eight-H100 checks

- Tying the retention gates recovered scalar Complement bitwise. An independent FP64 reference gave maximum relative L2 error below 0.00167 and minimum cosine above 0.9999986 for sampled width-1,536 outputs and gradients. All retention rows received gradients. The scalar path matched the archived kernel bitwise in both directions.
- Initial logits, shared weights and optimizer ownership matched the control. A variable-length CORE check covered 22 tasks at up to 32 examples per task. The subsequent eight-rank FSDP synthetic pass at 256 tokens per rank produced finite gradients on all 485 trainable tensors.
- The model has 1,357,336,946 parameters and 4,691,014,723 theoretical training FLOPs per token, 0.3984% above Dense. On shared H100s at 4 × 2,048 × 1,536, the residual read and write took 514.5 µs including backward versus 345.9 µs for Complement. These are medians over eight rank medians of 31 interleaved CUDA Graph replays. The timings exclude the branch and optimizer.

## Queue

Queued at 12:42 Beijing time on 21 December 2026 after [Group16-SD](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/73c146db). A separate three-step check on real data precedes the fresh run `dense-Flat-Complement-Group16-2k-seed42` at [8347b61](https://github.com/lululu39/NextTransformer/tree/8347b618de2d2cbeb016e03ab73202834c9e95c3).

The ClimbMix order, tokenizer, uv.lock, 23-layer backbone, width 1,536, FFN 6,144 and native optimizer match the original Complement. Seed 42, BF16, eight H100s and eight accumulation steps of eight 2,048-token sequences per GPU give 1,048,576 tokens per update. The 1,526,378 auxiliary parameters use AdamW at peak LR 0.000848528137423857. Keep the 40-step warmup and 46,875-step schedule. Validate BPB every 250 steps and stop with a resumable checkpoint at 2,000 updates (2,097,152,000 input tokens). Full CORE starts at 8K.
