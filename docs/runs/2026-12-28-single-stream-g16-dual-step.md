# Dual G16 with one independent scalar step per token and sublayer

[Model](../../nexttransformer/methods/single_stream_g16_dual_step/__init__.py) ·
[Kernel](../../nexttransformer/methods/single_stream_g16_dual/kernels.py) ·
[Preset](../../configs/residual/single_stream_g16_dual_step.json) ·
[Cost proof](../../evidence/costs/single-stream-g16-dual-step-20261228/single_stream_g16_dual_step.json)

The parent is [Dual G16](2026-12-28-single-stream-g16-dual.md), run
`89c1059a`. Preserve its full-width 32-row projection. Its two families
are called beta (retention) and eta (writing) in this experiment. The
parent's grouped write is logged as alpha in the historical run.
The new alpha is an independent D-to-1 step using the existing normalized
branch input, following [Simple VelRes + alpha](2026-12-28-velres-simple-g16-alpha.md).

```text
q = RMSNorm(h)
alpha = 2 sigmoid(s dot(w, q) + b)
u = alpha F(q)
h_next[g] = beta[g] h[g] + eta[g] u[g]
```

Every attention and FFN has its own w, b, s, including the last FFN.
The 46 steps start with w = 0, b = log(0.05/1.95) and s = 0.01, giving
alpha = 0.05. All 736 beta and 736 eta gates retain the original initial
values 0.99 and 1.0. The separate `single_stream_g16_dual_alpha05`
control changed the grouped write initialization and has no scalar step.

Triton computes the step and modulated displacement inside the grouped
update, retaining FP32 arithmetic until the BF16 write. The projection
backward adds the scalar contribution to the input gradient before
rounding. Validation records the scalar distribution under `alpha/`
and grouped distributions under `beta/` and `eta/` using the existing
[gate tracker](../../launch/train_single_stream_forgetting.py).

All 261 parent tensors matched at initialization. The new parameters use
the same auxiliary AdamW group. The model has 1,358,143,780 parameters,
up 70,748. The FLOPs audit gives +0.3615% vs Dense. Eight-rank checks
covered FP64 parity at initialization and nonzero gates, 22 capped CORE
tasks and finite FSDP gradients after evaluation.

Run `dense-single-stream-g16-dual-step-fast-8k-seed42` from scratch
through step 8,000 under the unchanged 46,875-step schedule. Keep the
23 layers, FFN 6,144, seed 42, BF16, FA3, ClimbMix order, 2,048 context,
8 H100s and 1,048,576 tokens per update. Evaluate BPB every 250 steps and
full CORE-22 at 8K. The parent curve is available through 4K.
