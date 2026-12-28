# G16 uniform with a scalar write gate

The [preset](../../configs/residual/single_stream_g16_alpha.json) adds one
token-dependent write gate to each attention and FFN sublayer of
[single-stream G16 uniform](2026-12-28-single-stream-g16-uniform.md).

```text
q = RMSNorm(h)
beta = sigmoid(W_beta q + b_beta)
alpha = 2 sigmoid(W_alpha q + b_alpha)
u = branch(q)
h_next[g] = beta[g] h[g] + alpha u[g]
```

The [implementation](../../nexttransformer/methods/single_stream_g16_alpha/__init__.py)
appends a seventeenth row to each full-width gate projection. Its zero
weights and zero bias give alpha = 1. The first 16 rows still start at
beta = 0.99. Both gates share the branch input. All 70,702 new parameters
belong to the existing auxiliary AdamW group. The skip, branch and both
gate paths use ordinary gradients.

The [Triton kernels](../../nexttransformer/methods/single_stream_g16_alpha/kernels.py)
reuse the G16 projection, compute alpha in the residual update and accumulate
both gate contributions to the gradient of q in FP32. The [tests](../../tests/test_single_stream_g16_alpha.py)
compare nonzero updates at alpha = 1 with the parent and check the forward
and gradients of learned gates against an independent FP64 implementation.

## Run

Start `dense-single-stream-g16-alpha-8k-seed42` from scratch with seed 42,
eight H100s, BF16, FA3, ClimbMix, 2,048-token context, microbatch 8 and eight
accumulation rounds. Stop at 8,000 steps on the original 46,875-step schedule,
keeping the 2K checkpoint and the 8K CORE-22 evaluation and checkpoint.
The [proof](../../evidence/costs/single-stream-g16-alpha-20261228/single_stream_g16_alpha.json)
counts 1,357,012,502 parameters and a +0.209% gap to the reference budget.

The [launcher](../../launch/train_single_stream_forgetting.py) measures both
gates during scheduled BPB validation at step zero and every 250 steps.
Each alpha JSON file contains 1,000 bins over [0, 2], mean, standard deviation,
minimum and maximum for each of the 46 sites. W&B receives 500-bin histograms
under `alpha/` and per-site means under `alpha_mean/`. Beta retains its
original local per-group statistics and pooled W&B panels.
