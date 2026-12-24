# Four-band MemRes with additive writes

Run these two fresh 2,000-step controls after the [fixed-retention single stream](2026-12-23-memres-single.md). Both use the final [four-band MemRes-D](2026-12-22-memres-d-four-band.md) recipe. Compare the same periodic validation events from [214ba14f](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/214ba14f), which reached 0.806249 BPB at 2,000 updates.

Let U be the full position update obtained by scaling the raw branch output parallel and perpendicular to the incoming memory. The post-smear initial state, zero memory, normalized lookahead, branch, position update and retention are shared. All projections use the FP32 step and position before casting back to BF16.

```text
h_next = h + U
b = beta(h) * m
u = U - proj_h_next(U)

G16-Momentum   m_next = b + eta(h) U
G16-Add        m_next = b + eta(h) u
MemRes-D       m_next = b + eta(h) (u - proj_u(b))
```

The first contrast measures the complementary projection under additive writing. The second measures the Delta subtraction at fixed complementary displacement. Momentum here describes the memory recurrence. Both models still use a separate additive position path and the same token-dependent controls. The last FFN only updates the position. The [earlier Add run](2026-12-21-group16-add-sd.md) used Soft Force and a different normalization and initialization recipe.

| Order | Method | W&B run name | Parameters | Relative FLOPs |
|---|---|---|---:|---:|
| 1 | [G16-Momentum](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/configs/residual/memres_g16_momentum.json) | dense-MemRes-G16-Momentum-FourBand-2k-seed42 | 1,357,198,616 | +0.2910% |
| 2 | [G16-Add](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/configs/residual/memres_g16_add.json) | dense-MemRes-G16-Add-FourBand-2k-seed42 | 1,357,198,616 | +0.3250% |

The [shared implementation](https://github.com/lululu39/NextTransformer/tree/37da625975ff230da017a1462952e85eca8ac77c/nexttransformer/methods/memres_g16_momentum/) reuses the original site, read kernel and four-band initializer. The [Add plugin](https://github.com/lululu39/NextTransformer/tree/37da625975ff230da017a1462952e85eca8ac77c/nexttransformer/methods/memres_g16_add/) selects the complementary path at compile time. The new [cost proofs](../../evidence/costs/memres-g16-additive/summary.json) pass the 1% limit on the same 23-layer shell with width 1,536 and FFN width 6,144.

The [write tests](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/tests/test_memres_g16_additive.py) compare both forward and backward against an independent FP64 oracle, including the terminal FFN, zero memory and zero force. A constructed example distinguishes the three writes. Both models matched all 398 parameter tensors, optimizer grouping and initial logits of the four-band control. Eight H100s ran the checks including capped CORE-22 with 463 input shapes, then synthetic FSDP backward with finite gradients for all 395 trainable tensors per model.

Each run starts after a separate three-step, full-batch real-data check with tracking disabled. Use the pinned uv.lock, seed 42, ClimbMix order and tokenizer from the four-band run, 8 H100s, BF16, 2,048-token context, microbatch 8 and 8 accumulation steps. Retain the original 46,875-step Muon and AdamW schedule, 40-step warmup and auxiliary peak LR of 0.000848528137423857. Record periodic validation every 250 steps, checkpoints every 500 steps, and stop after the 2,000-step validation and complete resumable checkpoint at 2,097,152,000 input tokens per arm. These prefixes end before the first scheduled CORE event.

## Momentum extension to 4,000 updates

At 20:30 Beijing time on 23 December, a continuation was queued for [G16-Momentum run a1023078](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a1023078) before the pending G16-Add run. Keep the original run ID and its historical name, including the 2k suffix. Both segments use [649713d](https://github.com/lululu39/NextTransformer/tree/649713d57002b2c65d7f3c4d87e7741ec4b91545). Resume the complete 2K checkpoint, including all rank-local optimizer, RNG and data states. The extra 2,000 updates use the original 46,875-step schedule, with the same seed, batch, data order, BF16 precision, optimizer, validation cadence and dependency lock. The new segment ends after step 4,000, validation and checkpointing at 4,194,304,000 cumulative tokens. G16-Add retains its original fresh 2K plan. The pending Single-Raw training was cancelled.

The decision to extend used the first six scheduled nonzero validation events. Momentum had lower BPB than the four-band Delta control at all six. At step 1,500 the two values were 0.816527 and 0.818153. Compare both arms at matched steps. The direct comparison changes both the displacement projection and the Delta subtraction. The G16-Add arm separates their effects over the common 2K prefix.
