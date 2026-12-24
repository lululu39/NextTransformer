# G16 Momentum backward benchmark

[Candidate](../../nexttransformer/methods/memres_g16_momentum/fused_backward.py) · [Timing and full-shape parity](../../launch/benchmark_momentum_read.py) · [Tests](../../tests/test_momentum_fused_backward.py) · [Training run](2026-12-23-momentum-retention-controls.md)

This is an opt-in benchmark for dynamic G16 at widths 1,536 and 1,024. The default model and the ongoing four-band Dense run keep their original execution paths.

## What changed

Keep the original FP32 gate reductions in the forward pass and the existing position and memory write. In backward, the read incorporates the two gradients from the write with the existing BF16 rounding order. A single set of Tensor Core tiles covers all 20 weight rows, using the same two BF16 parts per control gradient. The bias gradient keeps the original order of summation in groups of 16 and 4.

For a future MoE adapter, pass the returned state views into the write to connect both gradient paths. For BF16-sharded weights the read forms its control projection in FP32. The terminal FFN continues to use the standard three-control read.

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

## Reproduction

With the original locked environment and site configured, run on eight available devices from the repository root.

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NANOCHAT_DTYPE=bfloat16 PYTHONPATH=. \
  python -m torch.distributed.run --standalone --nproc-per-node=8 \
  launch/benchmark_momentum_read.py --output .agent-work/g16-timing --memory-fraction 0.14
```

The harness writes per-rank samples for the two timing rows. Use sorted sample index 10 of 101 on each rank, then take the median across ranks.
