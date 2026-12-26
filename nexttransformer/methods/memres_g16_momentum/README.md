# VelRes (Velocity Residual)

The default [signed VelRes](../../../docs/runs/2026-12-25-velres-signed.md) uses a bounded signed velocity coefficient at all reads, including the terminal prediction. Use the [Dense preset](../../../configs/residual/velres_signed.json) or the [MoE port](../../../moe/methods/velres/). The [two-way softmax](../../../docs/runs/2026-12-25-velres.md) and original linear lookahead remain separate controls.

## Original signed lookahead control

[Model and reference equations](./__init__.py) · [Fused BF16 kernels](./kernels.py) · [Tests](../../../tests/test_memres_momentum_gates.py) · [Compute audit](../../../evidence/costs/memres-momentum-fp32-scales/summary.json) · [Runs](../../../docs/runs/2026-12-23-momentum-retention-controls.md)

VelRes carries a position h and a velocity m for each token. Both have width D. The velocity stores a running memory of past displacements. The position starts at the native smear output and velocity starts at zero. Attention and MLP sublayers share the update rule and have separate parameters.

```text
q = RMSNorm(h + μm)
F = Branch(q)
U = α∥ F∥ + α⊥ F⊥
h_next = h + U
m_next[g] = β[g] m[g] + η U[g]
```

Split F along the incoming full-width m. When m is zero, the parallel component is zero. Both writes use the same FP32 step U before rounding the states to BF16. The final FFN reads memory and only writes h.

The lookahead μ, step sizes α and write rate η are predicted from the full position. They start at 0, 0.05 and 0.5 respectively. Only the retention gates vary across these configurations. The four bands assign 0.2, 0.4, 0.6 and 0.8 to consecutive quarters of the channel axis.

| Configuration | Gates per write | Initial β | Gate input |
|---|---:|---|---|
| [VelRes, default G16](../../../configs/residual/memres_g16_momentum.json) | 16 | Four bands | Full position |
| [G16 Uniform](../../../configs/residual/memres_g16_momentum_beta75.json) | 16 | 0.75 | Full position |
| [G1](../../../configs/residual/memres_g1_momentum.json) | 1 | 0.75 | Full position |
| [G4](../../../configs/residual/memres_g4_momentum.json) | 4 | Four bands | Full position |
| [G16 Static](../../../configs/residual/memres_g16_momentum_static.json) | 16 | Four bands | Learned per-sublayer biases |

Each G16 gate controls 96 contiguous channels at D = 1,536. Gates that start with the same bias train independently. Each ablation plugin selects the rates and gate input on the shared model.

## Checkpoints and archive

VelRes retains the original `memres_*_momentum*` method IDs for checkpoint compatibility. All five presets preserve parameter names, shapes and registration order. In the two dynamic G16 presets the first retention logit precedes the write-rate logit. The other presets put the write-rate logit first. The kernels preserve both checkpoint layouts.

Resume existing training with the original source revision and configuration recorded by each run. The [four-band run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a1023078) uses [649713d](https://github.com/lululu39/NextTransformer/tree/649713d57002b2c65d7f3c4d87e7741ec4b91545). The four retention ablations use [861e702](https://github.com/lululu39/NextTransformer/tree/861e702925407490c3a41e1fe3642a4b349c4a7c).

The [December 24 archive](https://github.com/lululu39/NextTransformer/tree/37da625975ff230da017a1462952e85eca8ac77c) preserves MemRes-D, G16-Add and the single-stream variants, including the original code, tests and configurations. Fetch the tag with `git fetch origin tag archive/memres-experiments-20261224`. The [earlier archive](../chordres_flat/README.md#archived-memory-experiments) covers earlier memory rules.

## Verification

On eight H100s, the shared implementation matched the archived G16 initialization across 398 parameter tensors and nine optimizer groups. The original 8K checkpoint loaded strictly. Logits and cross-entropy matched bitwise for eight sequences of 2,048 tokens. A capped variable-length CORE-22 check was followed by an FSDP backward on 256 tokens per rank. Loss and the gradients of all 395 trainable tensors matched bitwise. At widths 128 and 1,536, direct comparisons also covered the gate layouts for G1, G4, G16, Static and the terminal FFN. The five configurations retain their parameter counts and calibrated training FLOPs.

## Shared training path

Use a separate `MomentumSite` for each residual connection. Pass the branch callable and its arguments to `step`. The branch receives the normalized lookahead as its first argument. The same interface accepts attention, dense FFN and expert FFN branches.

```python
h, memory = attn_site.step(h, memory, layer.attn, ve, cos_sin, window, None)
h, memory = ffn_site.step(h, memory, layer.mlp)
```

All five presets use the [fused backward](./fused_backward.py) for gradient-enabled CUDA BF16 training. The method combines the state gradients from the branch and write in the read backward, preserving the original BF16 rounding order. The terminal FFN also uses this path and returns `None` for the outgoing memory. Evaluation and standalone reads retain their regular forward. Existing runs remain pinned to their training revisions.

The [benchmark](../../../docs/runs/2026-12-24-momentum-backward.md) reports timings for the 20-control G16 residual module only.
