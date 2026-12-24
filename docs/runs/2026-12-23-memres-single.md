# Single-stream MemRes and explicit retention

Pause the [four-band 2D run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/214ba14f) at its complete 40,000-step checkpoint, after validation and full CORE-22. Keep the original run and all eight optimizer, RNG and dataloader shards for a later continuation at step 40,001. Only the fixed-retention variant is queued to train from scratch. The G16 variant was withdrawn after the initialization checks, before any training.

| Status | Method | Retention | Parameters | FLOPs vs. anchor |
|---|---|---|---:|---:|
| Queued | [memres_single](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/configs/residual/memres_single.json) | Fixed at 1 | 1,355,881,316 | +0.1102% |
| Checks only | [memres_single_g16](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/configs/residual/memres_single_g16.json) | 16 full-width gates | 1,357,012,548 | +0.2617% |

Both use the same [implementation](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/nexttransformer/methods/memres_single/__init__.py) and [fused write](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/nexttransformer/methods/memres_single/kernels.py) at all 46 attention and MLP sites, including the last FFN. Only h persists across depth. The trial point defines a direction and is never carried.

```text
U = Branch(RMSNorm(h))
x = h + U
u = U - proj_x(U)
b = h                          (fixed retention)
b = beta(h) * h                (G16 retention)
h_next = b + eta(h) * (u - proj_u(b))
```

The two arms retain directional erasure. The first removes the explicit retention head. In exact arithmetic, for nonzero u, u is orthogonal to h + U, so proj_u(h) = -u and the fixed-retention update simplifies to h + 2 eta u. The second directly multiplies the main stream by the original four-band gates. Both use a shared token-dependent Delta rate initialized to 0.5, zero projection weights and a trainable write modulation scale initialized to 0.01. In the second model each group of 96 channels has an independent gate reading all 1,536 input channels. Four consecutive gates start at each of 0.2, 0.4, 0.6 and 0.8. The extra 1,131,232 parameters are exactly the 16 gate weight rows and biases per site.

A zero direction gives a zero projection. The direct write term remains differentiable at the native zero initialization of the attention output and MLP down projections. With all U zero, the first arm initially carries h unchanged. In the second, each group initially retains beta raised to the 46th power. There is no compensating shortcut, normalization, retention floor or alternative initialization. A paired training comparison would measure direct decay in this single-stream architecture. The G16 initialization diagnostic alone gives no estimate of its trained performance. Comparisons with the [2D model](2026-12-22-memres-d-four-band.md) also change the lookahead and directional branch scaling.

## Protocol and checks

Use seed 42, the same ClimbMix manifest and tokenizer, 23 layers, width 1,536, FFN width 6,144, native smear and VE, BF16, 8 H100s, context 2,048, microbatch 8 and 8 accumulation steps. The fixed-retention run uses 2,000 updates (2,097,152,000 tokens) of the original 46,875-step Muon and AdamW schedule, including 40 warmup steps. The auxiliary AdamW peak LR is 0.000848528137423857. The new W&B run is separate from the 2D run. Validate every 250 steps and checkpoint every 500. The 2K segment has no scheduled CORE event.

[Cost proofs](../../evidence/costs/memres-single/summary.json) and fingerprints passed. Eight-GPU checks covered [forward and backward parity](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/tests/test_memres_single.py) with a double-precision reference, equality at unit retention, and all 169 shared parameter tensors against the original seed. A capped CORE check covered all 22 tasks and 463 input shapes, followed by a synthetic FSDP backward with finite gradients for all 304 trainable tensors in each model. All 46 branch output projections received gradients. This diagnostic measured terminal hidden RMS near 1 and 1.77e-5 respectively at initialization. These figures describe initialization only.

## Queue

Armed on 23 December 2026 at 17:46 Beijing time. The controller waits for full validation, CORE-22, a committed nine-file checkpoint and the matching training cursor at 40K. It checks the saved file hashes, model configuration, RNG, optimizer state and eight data cursors before handing off the GPUs. The queue contains one three-update full-batch smoke check with tracking disabled, then one fresh run named `dense-MemRes-Single-NoForget-2k-seed42`. Both use [revision 304f823](https://github.com/lululu39/NextTransformer/tree/304f82389375cd25b1f6537b5835c6ec3fb0ab19) with its unchanged dependency lock. The queue ends after the 2K checkpoint and validation. Further continuation of the four-band 2D run is pending.
