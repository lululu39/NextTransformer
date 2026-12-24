# G16 Momentum backward benchmark

[Fused backward](../../nexttransformer/methods/memres_g16_momentum/fused_backward.py) · [Timing and full-shape parity](../../launch/benchmark_momentum_read.py) · [Tests](../../tests/test_momentum_fused_backward.py) · [Training run](2026-12-23-momentum-retention-controls.md)

The [initial benchmark](https://github.com/lululu39/NextTransformer/tree/261b352a23aa46bb71120e38545e5ad124029b03) tested the backward as an opt-in path. All Momentum training presets now use this backward on CUDA BF16 through the shared sublayer API. The ongoing [four-band Dense run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a1023078) remains on its original [training revision](https://github.com/lululu39/NextTransformer/tree/649713d57002b2c65d7f3c4d87e7741ec4b91545), including any later resume.

## What changed

Keep the original FP32 gate reductions in the forward pass and the existing position and memory write. In backward, the read incorporates the two gradients from the write with the existing BF16 rounding order. A single set of Tensor Core tiles covers all 20 weight rows, using the same two BF16 parts per control gradient. The bias gradient keeps the original order of summation in groups of 16 and 4.

For new integrations call `site.step(h, memory, branch)`. That method passes the returned state views into the write to connect both gradient paths. For BF16-sharded weights the read forms its control projection in FP32. The original timing harness exercises the equivalent low-level pairing shown below.

```python
q, controls, h_write, m_write = read_for_write(site, h, memory)
force = branch(q)
h, memory = Write.apply(h_write, m_write, force, controls, site.eta_first)
```

## Timing

Eight shared H100 80 GB GPUs, PyTorch 2.9.1+cu128, BF16 states, one nonterminal read and write. Each rank checked identical outputs and gradients on its full input before interleaving 101 CUDA Graph replays per implementation and measurement. Entries are medians of the eight rank-level 10th percentiles, in microseconds. The gate parameters are FP32 for Dense and BF16 for the MoE shape. The synthetic branch output is fixed within a pair. The benchmark excludes the branch, optimizer and distributed synchronization.

| Per-GPU shape | Forward stock | Forward candidate | Forward + backward stock | Forward + backward candidate | Time saved |
|---|---:|---:|---:|---:|---:|
| Dense 8 × 2,048 × 1,536 | 273.74 | 273.10 | 792.27 | 663.01 | 16.3% |
| MoE 8 × 4,096 × 1,024 | 339.02 | 339.58 | 1,049.87 | 849.49 | 19.1% |

All eight ranks improved on the combined measurement. The P10 statistic reduces the effects of scheduling delays on shared devices. Median-of-median times were 797.82 to 667.36 µs for Dense and 2,407.22 to 853.84 µs for the MoE shape. The latter stock timing includes substantial interference. Peak additional allocated memory for the isolated forward and backward was 395.84 to 395.55 MiB for Dense and 530.60 to 529.87 MiB for MoE. End-to-end training throughput remains unmeasured.

## Numerical checks

- With the four-band Dense 8K checkpoint, all eight ranks matched logits and cross-entropy bitwise on one 2,048-token development sequence per rank. After capped CORE-22 evaluation, FSDP loss and all 395 trainable parameter gradients matched bitwise at 256 tokens per rank.
- A separate synthetic eight-rank FSDP check used the native d1024-240tpp MoE FFN, its gated normalization and its 256-expert Top-4 router. Ordered routes, read activations and controls matched for all 262,144 tokens. The maximum relative L2 gradient difference against the reference was 5.82e-6, compared with 6.29e-6 for a repeated reference pass. These are single-FFN measurements. No full MoE training was launched.
- A separate exploratory Tensor Core forward projection reduced the isolated pair time by about 31% with FP32 control parameters. The changed floating-point reduction order yielded 1.60% relative gradient error on the Dense checkpoint and changed expert membership for 28 of 262,144 tokens on the synthetic MoE FFN. We excluded that projection from the candidate.

## Initial G16 default checks

The [first integration](https://github.com/lululu39/NextTransformer/tree/c2ab7a31da52945932d0c89e33d905bea6a0c327) selected the fused backward for gradient-enabled training at the 45 dynamic G16 memory writes. Evaluation, the terminal FFN, G1, G4 and G16 Static kept the regular kernel in that revision. The [updated calibration](../../evidence/costs/memres-momentum-fused/summary.json) preserves all five model configurations, parameter counts and training FLOPs. The MoE timing used the input shape of the d1024 track.

The integrated default was tested against the previous implementation on eight H100s using the 8K four-band checkpoint. After the capped CORE-22 check, all 45 writing sublayers executed the fused backward. Logits, cross-entropy, FSDP loss and all 395 trainable parameter gradients matched bitwise. Each rank passed 30 tests covering the two dynamic G16 configurations, alternate gate counts, static retention and evaluation.

## Sharing the kernel across Momentum presets

The [shared path](../../nexttransformer/methods/memres_g16_momentum/README.md#shared-training-path) supports the 3, 4, 5, 8 and 20 projected control rows used by the five presets, including terminal sites. It handles partial 128-channel tiles. The [shared-path calibration](../../evidence/costs/memres-momentum-shared/summary.json) preserves model shapes, parameter counts and theoretical FLOPs. The timing figures above apply only to the benchmarked dynamic G16 shapes.

After the change to the shared entry point, an eight-rank replay with the four-band 8K checkpoint counted 46 fused backward calls including the terminal FFN. All logits, losses and 395 gradient tensors matched the preceding implementation bitwise. An isolated FSDP test of the same entry point with the native d1024 MoE FFN reproduced every ordered Top-4 route over 262,144 synthetic tokens. This check covers the branch interface. It does not add a new MoE training configuration.

## BF16 scale gradients

The [shared read](../../nexttransformer/methods/memres_g16_momentum/__init__.py) now promotes each shared modulation scale to FP32 before expanding it over projection rows. This lets backward sum the row contributions in FP32 and round once when returning to the BF16 parameter. Promoting after expansion rounded individual contributions before summing. The [updated calibration](../../evidence/costs/memres-momentum-fp32-scales/summary.json) keeps the same parameter and FLOP counts.

The eight-H100 synthetic FSDP check used one native d1024 MoE FFN with 256 experts, Top-4 routing, BF16 parameters and FP32 reduction. Every rank used 8 × 4,096 tokens, with fixed seeds 42 for the model and 492 + rank for inputs. Measurements pool FP64 inner products and squared norms across ranks.

- Holding the FFN output and the gradient entering the read fixed isolated the residual. The prior late cast reproduced a 0.075176% parameter gradient error, entirely in `mix_scales`. With early promotion, both input gradients and all 15 parameter gradients matched bitwise.
- Three unmodified FFN replays on the same inputs gave pooled parameter gradient relative L2 error 0.000578% and cosine 0.999999999983. Repeated reference runs gave 0.000561% and 0.999999999984. The lowest individual parameter tensor cosine in the fused comparison was 0.998884 for the two-element `site.steps` tensor. All ordered expert routes matched. Bitwise equality applies to the controlled check only.

## Reproduction

With the original locked environment and site configured, run on eight available devices from the repository root.

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NANOCHAT_DTYPE=bfloat16 PYTHONPATH=. \
  python -m torch.distributed.run --standalone --nproc-per-node=8 \
  launch/benchmark_momentum_read.py --output .agent-work/g16-timing --memory-fraction 0.14
```

The harness writes per-rank samples for the two timing rows. Use sorted sample index 10 of 101 on each rank, then take the median across ranks.
