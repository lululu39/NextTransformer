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
| 1 | [G16-Momentum](../../configs/residual/memres_g16_momentum.json) | dense-MemRes-G16-Momentum-FourBand-2k-seed42 | 1,357,198,616 | +0.2910% |
| 2 | [G16-Add](../../configs/residual/memres_g16_add.json) | dense-MemRes-G16-Add-FourBand-2k-seed42 | 1,357,198,616 | +0.3250% |

The [shared implementation](../../nexttransformer/methods/memres_g16_momentum/) reuses the original site, read kernel and four-band initializer. The [Add plugin](../../nexttransformer/methods/memres_g16_add/) selects the complementary path at compile time. The new [cost proofs](../../evidence/costs/memres-g16-additive/summary.json) pass the 1% limit on the same 23-layer shell with width 1,536 and FFN width 6,144.

The [write tests](../../tests/test_memres_g16_additive.py) compare both forward and backward against an independent FP64 oracle, including the terminal FFN, zero memory and zero force. A constructed example distinguishes the three writes. Both models matched all 398 parameter tensors, optimizer grouping and initial logits of the four-band control. Eight H100s ran the checks including capped CORE-22 with 463 input shapes, then synthetic FSDP backward with finite gradients for all 395 trainable tensors per model.

Each run starts after a separate three-step, full-batch real-data check with tracking disabled. Use the pinned uv.lock, seed 42, ClimbMix order and tokenizer from the four-band run, 8 H100s, BF16, 2,048-token context, microbatch 8 and 8 accumulation steps. Retain the original 46,875-step Muon and AdamW schedule, 40-step warmup and auxiliary peak LR of 0.000848528137423857. Record periodic validation every 250 steps, checkpoints every 500 steps, and stop after the 2,000-step validation and complete resumable checkpoint at 2,097,152,000 input tokens per arm. These prefixes end before the first scheduled CORE event.
