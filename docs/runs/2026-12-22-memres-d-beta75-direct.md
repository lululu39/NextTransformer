# MemRes-D post-smear normalization control at 2K

[Direct state configuration](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/memres_d_beta75.json) · [Model](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/memres_d/__init__.py) · [Initialization](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/memres_d_beta75/__init__.py) · [Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_memres_d.py) · [Cost](../../evidence/costs/memres-d/summary.json)

This fresh trial isolates the effect of the extra normalization on the initial residual state. Compare to the first 2,000 steps of [48fa1366](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/48fa1366) using exactly the same training recipe, full-channel G16 controls and sigmoid initialization. All 16 independently learned retention rates start at 0.75. The shared Delta rate starts at 0.5.

    x = Smear(RMSNorm(Embedding(tokens)))
    Previous    h0 = unit_rms(x)
    Current     h0 = x
    Both        m0 = 0

The SingleNorm lookahead, control projections and Delta write share the original kernels. The model has 1,357,198,616 parameters. At initialization the two methods have identical parameter tensors. Nonzero smear and perturbed branch weights verify that only the initial position changes. The eight-H100 preflight covered variable-length CORE-22 with up to 32 examples per task followed by an FSDP backward with finite gradients for all 395 trainable tensors.

Use [5239f39](https://github.com/lululu39/NextTransformer/tree/5239f39), its locked environment, the original ClimbMix order and tokenizer, seed 42, BF16, 2,048 tokens per sequence, eight H100s, eight sequences per microbatch and eight accumulation steps. Retain the 46,875-step Muon and AdamW schedule with 40 warmup updates, auxiliary peak LR 0.000848528137423857, BPB every 250 steps and rolling checkpoints every 500 steps. End at 2,097,152,000 input tokens and save a resumable checkpoint. Full CORE is outside this segment.

| Step | Previous 0.75 BPB |
|---:|---:|
| 250 | 0.984503 |
| 500 | 0.897334 |
| 750 | 0.859345 |
| 1,000 | 0.839515 |
| 1,250 | 0.826678 |
| 1,500 | 0.818078 |
| 1,750 | 0.810907 |
| 2,000 | 0.805873 |

The three-step real-data smoke check confirmed all 398 parameter tensors were identical to the original initialization on every rank. The [fresh run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/5f81ee61) started at 11:13 Beijing time on 22 December 2026. It follows the requested early stop of the interpolation trial after logging step 830.

## Continuation to 4,000 updates

At 12:23 Beijing time on 22 December 2026 the same run was queued to resume from its complete step-2,000 checkpoint. Keep the original code revision, optimizer, RNG, all eight packing cursors, W&B ID and training schedule. Preserve the 2K checkpoint separately from rolling checkpoints. The continuation adds 2,000 updates for a cumulative 4,194,304,000 tokens. Validate every 250 updates, save the full state after the step-4,000 validation and stop. The first scheduled CORE milestone remains 8,000.

The matched [control with post-smear normalization](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/48fa1366) reached 0.785992 BPB at step 4,000.

## Continuation to 8,000 updates

At 13:09 Beijing time on 22 December 2026, the [same run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/5f81ee61) was queued to resume after the 4K checkpoint passes verification. Keep a separate copy of the 4K prefix. Resume at step 4,001 with the original optimizer and RNG state, all eight data cursors, the same source revision and the native 46,875-step schedule. Keep BPB validation every 250 updates and the 500-step rolling checkpoint interval. At step 8,000 (8,388,608,000 total input tokens), complete validation and full CORE-22 at context 2,048, then save and verify the resumable checkpoint.

The [matched control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/48fa1366) reached 0.773647 validation BPB and 0.224438 CORE at step 8,000.
