# Simple VelRes with a scalar step

[Preset](../../configs/residual/velres_simple_g16_alpha.json) ·
[Model](../../nexttransformer/methods/velres_simple_g16_alpha/__init__.py) ·
[Shared implementation](../../nexttransformer/methods/velres_simple_g16/__init__.py) ·
[Kernel](../../nexttransformer/methods/velres_simple_g16/kernels.py)

This paired experiment changes one feature of [Simple VelRes](2026-12-28-velres-simple-g16.md)
(run `498df908`, revision `cf1e67a`). Each of the 46 sublayers appends one
row to its full-width projection. That row sets a single token-dependent
step shared by both paths before BF16 state rounding.

```text
alpha = 2 sigmoid(s * dot(w, x) + b)
u     = alpha * F(q)
h'    = h + u
v'    = beta * v + eta * u
```

Here x is the existing normalized gate input. The row starts at zero,
its modulation scale at 0.01 and its bias at log(0.05/1.95), giving
alpha = 0.05. The 48 original rows, zero initial velocity and independent
16-row readout are unchanged. The branch update has no directional split.
The backward accumulates both position and velocity contributions into
alpha. Scheduled BPB passes add one scalar histogram per site under
`alpha/` alongside the existing signed read, retention and write statistics.

The [cost audit](../../evidence/costs/velres-simple-g16-alpha-20261228/velres_simple_g16_alpha.json)
counts 1,359,299,743 parameters (+70,748) and 0.5658% above the Dense
anchor. The 23-layer FFN-6144 backbone, seed 42, BF16, FA3, native optimizer
groups, ClimbMix order, 2,048-token context, 1,048,576 tokens per update
and 46,875-step schedule match the parent. Use eight H100s and the same
[gate logging entry point](../../launch/train_single_stream_forgetting.py)
for `dense-velres-simple-g16-alpha-46875-seed42`, starting from scratch.

Checks covered the input, internal transitions and final readout at 257 and
16,384 tokens per GPU. The largest relative L2 errors against FP64 with
BF16 state boundaries were below 0.000074 for outputs and 0.00321 for
gradients. All 2,270 gate distributions, 22 capped CORE tasks and an
eight-rank FSDP backward after evaluation passed. The paired comparison
measures the step's effect within Simple VelRes. SimpleHC is an external
reference with a different update and read path.
