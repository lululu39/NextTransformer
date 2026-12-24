# Four initial retention rates for MemRes-D

[Config](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/configs/residual/memres_d_four_band.json) · [Initializer](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/nexttransformer/methods/memres_d_four_band/__init__.py) · [Shared model and kernels](https://github.com/lululu39/NextTransformer/tree/37da625975ff230da017a1462952e85eca8ac77c/nexttransformer/methods/memres_d_beta75/) · [Test](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/tests/test_memres_d_four_band.py) · [Cost audit](../../evidence/costs/memres-d-four-band/summary.json)

The [direct-smear control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/5f81ee61) initializes every retention gate to 0.75. This fresh run uses four bands in the same order at all 45 memory writes.

| Groups | Channels | Initial retention |
|---|---:|---:|
| 1–4 | 1–384 | 0.2 |
| 5–8 | 385–768 | 0.4 |
| 9–12 | 769–1,152 | 0.6 |
| 13–16 | 1,153–1,536 | 0.8 |

Each gate still reads all 1,536 channels, scales its own 96 channels and has its own trainable bias and weight row. The shared Delta rate starts at 0.5. The terminal FFN reads memory and updates only the position. This comparison changes both the mean initial retention (0.75 to 0.5) and its spread. It measures the combined effect of the initialization choice. The [earlier four-band experiment](2026-12-21-single-norm-variants.md) used an extra post-smear normalization.

The independent MemRes-D implementation and the standalone 0.75 control share all parameters except for the initial values of the 45 write-bias tensors. Both have 1,357,198,616 parameters and cost 0.33976% above the Dense anchor. On eight H100s, the checks verified the 16 initial gate values, independent gradients within a band, full-width gate inputs, zero initial memory, direct post-smear position, shared weights and identical initial logits. A capped CORE-22 check covered 463 input shapes with up to 32 examples per task. The following synthetic FSDP backward produced finite gradients for all 395 trainable tensors.

The queue was armed at 16:23 Beijing time on 22 December 2026 behind the 0.75 run. A three-step real-data smoke check precedes the fresh run `dense-MemRes-D-FourBand-G16-8k-seed42` at [ac33815](https://github.com/lululu39/NextTransformer/tree/ac3381598987c2d170be6550bc79bc5126999206). Use the pinned uv.lock, seed 42, original ClimbMix manifest and tokenizer, BF16, 8 H100s, microbatch 8, context 2,048 and eight accumulation steps. Retain the native 46,875-step Muon and AdamW schedule, 40-step warmup and auxiliary peak LR 0.000848528137423857. Validate BPB every 250 steps with rolling checkpoints every 500 steps. Stop after 8,000 updates (8,388,608,000 input tokens), full CORE-22 and a complete resumable checkpoint.

## Full-budget continuation and default

The [four-band run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/214ba14f) completed the 8,000-step segment at 0.773520 validation BPB and 0.236920 CORE. The [all-0.75 control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/5f81ee61) reached 0.773643 and 0.228366 under the same schedule. The four-band configuration is the default for new Dense MemRes-D runs. Both named presets retain their original initialization for reproducibility.

On 22 December 2026 at 21:59 Beijing time, training resumed from the verified 8K checkpoint on the same W&B run. The controller preserved the 8K checkpoint and history separately. All eight ranks restored optimizer state, RNG and the original ClimbMix cursors at 512,000 sequences per rank. The first continued update was 8,001 at LR multiplier 1.0. The model, optimizer recipe, data, precision, batch size, evaluation schedule and training code revision stayed fixed.

The remaining 38,875 updates bring the cumulative training budget to 46,875 steps and 49,152,000,000 input tokens. The remaining full CORE-22 milestones are 16K, 24K, 32K, 40K and 46,875 steps. The native endpoint also saves the full model and optimizer checkpoint and evaluates final train and validation BPB. The launch controller verifies the final checkpoint files and runs the cumulative audit after training exits.
