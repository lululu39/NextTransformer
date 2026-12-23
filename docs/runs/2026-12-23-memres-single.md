# Single-stream MemRes and explicit retention

Pause the [four-band 2D run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/214ba14f) at its complete 40,000-step checkpoint, after validation and full CORE-22. Keep the original run and all eight optimizer, RNG and dataloader shards for a later continuation at step 40,001. The following experiments start from scratch.

| Order | Method | Retention | Parameters | FLOPs vs. anchor |
|---|---|---|---:|---:|
| 1 | [memres_single](../../configs/residual/memres_single.json) | Fixed at 1 | 1,355,881,316 | +0.1102% |
| 2 | [memres_single_g16](../../configs/residual/memres_single_g16.json) | 16 full-width gates | 1,357,012,548 | +0.2617% |

Both use the same [implementation](../../nexttransformer/methods/memres_single/__init__.py) and [fused write](../../nexttransformer/methods/memres_single/kernels.py) at all 46 attention and MLP sites, including the last FFN. Only h persists across depth. The trial point defines a direction and is never carried.

```text
U = Branch(RMSNorm(h))
x = h + U
u = U - proj_x(U)
b = h                          (fixed retention)
b = beta(h) * h                (G16 retention)
h_next = b + eta(h) * (u - proj_u(b))
```

The two arms retain directional erasure. The first removes the explicit retention head. In exact arithmetic, for nonzero u, u is orthogonal to h + U, so proj_u(h) = -u and the fixed-retention update simplifies to h + 2 eta u. The second directly multiplies the main stream by the original four-band gates. Both use a shared token-dependent Delta rate initialized to 0.5, zero projection weights and a trainable write modulation scale initialized to 0.01. In the second model each group of 96 channels has an independent gate reading all 1,536 input channels. Four consecutive gates start at each of 0.2, 0.4, 0.6 and 0.8. The extra 1,131,232 parameters are exactly the 16 gate weight rows and biases per site.

A zero direction gives a zero projection. The direct write term remains differentiable at the native zero initialization of the attention output and MLP down projections. With all U zero, the first arm initially carries h unchanged. In the second, each group initially retains beta raised to the 46th power. There is no compensating shortcut, normalization, retention floor or alternative initialization. This pair measures direct decay in this single-stream architecture. Comparisons with the [2D model](2026-12-22-memres-d-four-band.md) also change the lookahead and directional branch scaling.

## Protocol and checks

Use seed 42, the same ClimbMix manifest and tokenizer, 23 layers, width 1,536, FFN width 6,144, native smear and VE, BF16, 8 H100s, context 2,048, microbatch 8 and 8 accumulation steps. Both runs use 2,000 updates (2,097,152,000 tokens) of the original 46,875-step Muon and AdamW schedule, including 40 warmup steps. The auxiliary AdamW peak LR is 0.000848528137423857. W&B uses separate runs. Validate every 250 steps and checkpoint every 500. The 2K segments have no scheduled CORE event.

[Cost proofs](../../evidence/costs/memres-single/summary.json) and fingerprints passed. Eight-GPU checks covered [forward and backward parity](../../tests/test_memres_single.py) with a double-precision reference, equality at unit retention, and all 169 shared parameter tensors against the original seed. A capped CORE check covered all 22 tasks and 463 input shapes, followed by a synthetic FSDP backward with finite gradients for all 304 trainable tensors in each model. All 46 branch output projections received gradients. This diagnostic measured terminal hidden RMS near 1 and 1.77e-5 respectively at initialization. It is independent of the paired training results. Each fresh segment is gated by its own three-update, full-batch real-data smoke check with tracking disabled.
