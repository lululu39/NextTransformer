# MemRes-D retention initialization at 8K

The serial continuation queue was launched on 22 December 2026 at 02:32 Beijing time. Each trial resumes its own completed 2K segment. The aim is to compare two constant initial retention rates at the first full CORE milestone.

| Order | Initial retention | Saved run | 2K validation BPB | Source |
|---|---|---|---:|---|
| 1 | 0.75 | [48fa1366](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/48fa1366) | 0.805873 | [5d586c4](https://github.com/lululu39/NextTransformer/tree/5d586c4) |
| 2 | 0.50 | [e8023da3](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e8023da3) | 0.805610 | [c9db6a0](https://github.com/lululu39/NextTransformer/tree/c9db6a0) |

Both use full-channel SingleNorm G16, zero initial memory, 16 trainable retention gates and the same Delta update. The original [0.75](2026-12-22-memres-beta75-g16.md) and [0.50](2026-12-21-group16-single-read.md) configurations keep seed 42, their pinned uv.lock, BF16, eight H100s, 2,048-token context, microbatch 8 and eight accumulations. The global batch is 1,048,576 tokens. Both retain the 46,875-step Muon and AdamW schedule, including the auxiliary peak LR of 0.000848528137423857.

For each trial the preflight checked SHA-256 digests of model and all eight rank files, optimizer and RNG state, all eight buffered data cursors at 128,000 sequences per rank and the original W&B history through step 2,000. Each controller requires the same W&B ID and preserves the 2K checkpoint separately from rolling checkpoints. The next update is 2,001. Only the launch wrapper and explicit resume path change in the training command.

Each continuation adds 6,000 steps (6,291,456,000 tokens). Validate BPB every 250 steps. Retain the 500-step rolling checkpoint interval and two rolling checkpoints. At 8,000 updates and 8,388,608,000 cumulative tokens, run full CORE-22 at context 2,048 and save the complete resumable checkpoint before handoff. The queue ends after the second trial.
