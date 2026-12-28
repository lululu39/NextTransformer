# Single-stream G16 with four retention bands

The [G16 plugin](../../nexttransformer/methods/single_stream_g16/__init__.py)
keeps the [ordinary single-stream forgetting](2026-12-27-single-stream-forgetting.md)
update, including the gradient through the retained state. Each of the
23 attention and 23 FFN sites has its own 16 × 1,536 matrix and 16 biases.

```text
q = RMSNorm(h)
beta = sigmoid(W q + b)
u = branch(q)
h_next[g] = beta[g] * h[g] + u[g]     for g = 0, ..., 15
```

All gates read every channel. All 16 contiguous groups of 96 channels update
at every sublayer. W starts at zero. Biases are the logits of the VelRes
four-band rates 0.2, 0.4, 0.6 and 0.8, each repeated four times. They are
independently learned after initialization. The branch shares q with the
gate. The native residual scalars, input injection and backout remain frozen
and unused. With zero output projections, the initial per-band skip multiplier
across 46 sublayers is beta^46 before BF16 rounding and the final RMSNorm.

## Execution

Start `dense-single-stream-g16-four-band-8k-seed42` from scratch on eight H100s
using the [preset](../../configs/residual/single_stream_g16.json) and the
[existing logger](../../launch/train_single_stream_forgetting.py). Keep seed 42,
BF16, FA3, ClimbMix, 2,048-token context, microbatch 8 and eight accumulation
rounds. Run 8,000 updates on the original 46,875-step Muon and AdamW schedule
with the scalar control's auxiliary AdamW group. Retain the 2K checkpoint
and the 8K endpoint with CORE-22. BPB runs every 250 steps over 41,943,040
tokens. Each site reports pooled statistics in W&B and stores all 16
histograms locally in the corresponding beta JSON file.

The [cost proof](../../evidence/costs/single-stream-g16-20261228/single_stream_g16.json)
counts 1,356,941,800 parameters and a +0.1935% difference from the anchor.
The [Triton implementation](../../nexttransformer/methods/single_stream_g16/kernels.py)
uses FP32 projections and reductions. [Tests](../../tests/test_single_stream_g16.py)
check group order, full-channel conditioning, direct skip derivatives and
the forward and backward against an FP64 reference.
