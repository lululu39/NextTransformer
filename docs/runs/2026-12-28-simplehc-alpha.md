# Two-stream SimpleHC with a scalar branch step

[Plugin](../../nexttransformer/methods/simplehc_alpha/__init__.py) ·
[Kernel](../../nexttransformer/methods/simplehc_alpha/kernels.py) ·
[Preset](../../configs/residual/simplehc_alpha.json) ·
[Audit](../../evidence/costs/simplehc-alpha-20261228/simplehc_alpha.json)

Pair the original two-stream SimpleHC Fast run `a3f125f8` with
`dense-simplehc-2stream-k4-alpha-fast-8k-seed42`. Keep all 205 original
parameter tensors, two streams, groups of four sublayers, native pre/post
gates, group corrections and final sum. Each of the 46 attention and FFN
branches receives the same scalar modulation as
[Simple VelRes + alpha](2026-12-28-velres-simple-g16-alpha.md).

```text
q = current normalized D-dimensional branch input
alpha = 2 sigmoid(scale * dot(w, q) + bias)
output = alpha * branch(q)
```

Each sublayer has independent parameters. Set w to zero, scale to 0.01
and bias to log(0.05/1.95). The initial step is 0.05. The hook scales the
output once before either the within-group corrections or group write
consume it. Existing SimpleHC gate projections continue to use their own
group-entry state. The native auxiliary AdamW group owns all step parameters.
Use the [logging entry point](../../launch/train_single_stream_forgetting.py)
for alpha histograms during scheduled BPB passes.

The experiment preserves seed 42, ClimbMix order, 23 layers, FFN 6,144,
BF16, FA3, context 2,048, 8 H100s and 1,048,576 tokens per update.
Run from scratch through 8,000 updates of the 46,875-step schedule,
using the original research mode and `--speedups simplehc_fast`.
The cost audit gives 1,356,446,840 parameters and +0.1920% relative to
the Dense FLOPs anchor.

Eight-rank checks covered FP64 step parity, paired initialization, all
46 distributions, 22 capped CORE tasks, reference versus Fast hidden
states and gate gradients, and a post-evaluation FSDP backward.
The comparison tests adding the learned small step. Separating the effect
of initialization from learning would require an additional control.
