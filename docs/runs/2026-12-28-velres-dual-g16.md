# Signed VelRes with independent G16 write gates

[Dense preset](../../configs/residual/velres_dual_g16.json) ·
[Method](../../nexttransformer/methods/velres_dual_g16/__init__.py) ·
[Kernels](../../nexttransformer/methods/velres_dual_g16/kernels.py) ·
[Audit](../../evidence/costs/velres-dual-g16-20261228/velres_dual_g16.json)

Parent is [signed VelRes](2026-12-25-velres-signed.md) at revision
`50f2cdf`. Only the velocity write changes. Each of the 45 velocity-writing
sites predicts 35 numbers from the same full-width position input. The first
three retain the signed read and directional gains. Two adjacent sets of
16 rows predict retention and write gates for aligned 96-channel groups.

```text
x       = h / sqrt(mean(h²) + 1e-6)
beta    = sigmoid(s_beta  * W_beta  x + b_beta)
alpha   = sigmoid(s_alpha * W_alpha x + b_alpha)
h'      = h + u
v'[g]   = beta[g] * v[g] + alpha[g] * u[g]
```

The original directional displacement u feeds both paths before rounding.
Both projection matrices start at zero. Each gate family has its own
learnable scale starting at 0.01. The biases are the logits of these values.

| Groups (zero-based) | Initial beta | Initial alpha |
| --- | ---: | ---: |
| 0–3 | 0.2 | 0.979796 |
| 4–7 | 0.4 | 0.916515 |
| 8–11 | 0.6 | 0.800000 |
| 12–15 | 0.8 | 0.600000 |

The relation alpha = sqrt(1 - beta²) holds only at initialization.
The last FFN updates h and uses the original terminal signed read of
the updated h and incoming v. It has no velocity write or unused gate rows.

## Execution and checks

The Triton path combines the current write with the next signed read
across 44 boundaries, including attention to FFN and FFN to attention.
It explicitly rounds both updated states to BF16 before reading them.
Projection uses a single matrix multiply with two BF16 components of
each FP32 gate weight. The backward combines the two state gradients,
reconstructs u, and reduces the gate gradients by group. The unmodified
terminal site still owns the final normalization.

Use the [gate logging entry point](../../launch/train_single_stream_forgetting.py)
with the preset above. During scheduled BPB passes it aggregates 1,000-bin
histograms on [0, 1], min, max, mean and standard deviation for each gate
at each site and for each group. The local folders are `alpha/` and `beta/`.
W&B receives per-site means and 500-bin histograms.

The original 23 layers, FFN width 6,144, auxiliary AdamW group, zero
attention output and MLP down projections, seed 42, BF16, FA3, context
2,048, global batch 1,048,576 and 46,875-step schedule are unchanged.
The preset has 1,358,237,674 parameters, up 1,037,520 from signed VelRes,
and costs 0.44784% above the Dense FLOPs anchor. The Dense admission and
control-flow checks passed. The dependency lock is unchanged.

[Kernel tests](../../tests/test_velres_dual_g16.py) on eight H100s covered
257 and 16,384 rows per GPU, negative signed reads, unequal gains and zero,
small and large velocities. Fused and separate boundaries gave identical
BF16 outputs and identical gradients. Against the independent FP64 oracle
with BF16 branch boundaries, the largest relative L2 error was 0.000105
or less on outputs and 0.00243 or less on gradients. Minimum gradient
cosine was 0.999997. An eight-rank check verified paired initialization,
optimizer groups, all 1,440 gate histograms over 131,072 validation tokens,
22 capped CORE tasks and finite FSDP gradients after evaluation.

## Synthetic timing only

Eight H100s, same in-memory synthetic inputs, 8 sequences per microbatch,
8 accumulation rounds, native DDP and optimizer. Each measurement uses
the median of the last six of nine updates. No data loading, evaluation,
checkpointing or logging is included. The SimpleHC comparison uses the
two-stream preset, group size four and `simplehc_fast`.

| Method | Seconds/update | Tokens/s | MFU | Peak GiB/GPU |
| --- | ---: | ---: | ---: | ---: |
| Signed VelRes | 2.063 | 508,174 | 30.10% | 49.03 |
| Dual G16 VelRes | 1.988 | 527,374 | 31.28% | 49.12 |
| SimpleHC Fast | 1.941 | 540,288 | 31.96% | 45.74 |

Cross-layer fusion reduced the dual-gate update time from 2.005 to
1.988 seconds. Throughput remains 2.4% below SimpleHC Fast.
No formal training or full CORE evaluation was launched.
