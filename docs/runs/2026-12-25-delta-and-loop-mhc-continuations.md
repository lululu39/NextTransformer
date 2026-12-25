# Delta and recursive mHC continuations

Queue these two independent continuations in order after [signed VelRes](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/bc249029) reaches the end of its 46,875-step schedule. Preserve the original training and evaluation recipes, W&B IDs, output histories, optimizer states, rank RNG and data cursors.

| Run | Pinned source | Last complete step | Next update | Remaining updates | Remaining CORE-22 |
|---|---|---:|---:|---:|---|
| [Dense MemRes-D, four bands](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/214ba14f) | [ac33815](https://github.com/lululu39/NextTransformer/tree/ac3381598987c2d170be6550bc79bc5126999206) | 40,000 | 40,001 | 6,875 | 46,875 |
| [Loop mHC](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/4ecba82f) | [053c6f6](https://github.com/lululu39/NextTransformer/tree/053c6f624011115d4f51c0b302e7590779c64d02) | 33,500 | 33,501 | 13,375 | 40,000 and 46,875 |

The Dense formal run keeps the four-band Delta write. The recursive research run keeps the original NeMo mHC backend, including its variable-length CORE path. Both use their original uv lock, seed 42, BF16, FA3, eight H100s, eight sequences of 2,048 tokens per rank and eight accumulation rounds. Each retains the original 49,152,000,000-token budget, BPB every 250 updates, endpoint train and validation BPB, 2,048-token CORE limit and checkpoint policy. Neither continuation restarts warmup. The first LR multipliers are 0.264357 and 0.467022 respectively.

Before queuing, verify each model and all eight rank files against the checkpoint hashes, reload each saved data cursor, check optimizer and RNG payloads, match W&B and local history endpoints, and check the original native schedules through their final events. At launch use the explicit committed checkpoint path and require a same-ID W&B resume. Record a per-rank receipt after restore and after the first continued update.
