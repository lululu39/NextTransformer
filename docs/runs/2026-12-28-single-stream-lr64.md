# Single-stream residual with full-channel rank-64 gates

[Model](../../nexttransformer/methods/single_stream_lr64/__init__.py) · [Kernels](../../nexttransformer/methods/single_stream_lr64/kernels.py) · [Formal preset](../../configs/residual/single_stream_lr64.json) · [Compute audit](../../evidence/costs/single-stream-lr64-20261228/single_stream_lr64.json)

Each of the 46 sublayers has its own pair of independent bottlenecks.
Both consume the same pre-norm input as the branch. Each gate returns
one coefficient per channel and token.

```text
q = RMSNorm(h)
x_beta, x_alpha = split(W_down q, 64)
beta  = sigmoid(W_up_beta x_beta + b_beta)
alpha = 2 sigmoid(W_up_alpha x_alpha + b_alpha)
y = beta * h + alpha * branch(q)
```

The two halves of the packed 128 by 1,536 down matrix are independently
initialized from the bias-free linear default, uniform within ±1/sqrt(1536).
Both up matrices start at zero. Biases are log(99) and zero, respectively.
There is no intermediate activation, shared bottleneck, second stream or
straight-through derivative. All gate parameters retain the auxiliary
AdamW assignment of [Dual G16](2026-12-28-single-stream-g16-dual.md).

The gate uses the two linear maps of [KDA](https://arxiv.org/abs/2510.26692)
and draws on the tiled fusion in [SimpleHC Fast](../../flash_residuals/ops/simplehc/fast.py).
The down maps use one BF16 GEMM. A Triton tile computes both up projections,
sigmoids and the residual update. The backward recomputes gates on-chip,
uses tensor cores with FP32 accumulators and reduces partial bottleneck and
weight gradients. No full-channel gate activations are saved. The [tests](../../tests/test_single_stream_lr64.py)
compare with two unmerged projections, including nonzero up weights.

## Matched training prefix

Use the native FFN slope and 128-wide calibration grid with the 23-layer
depth locked. The baseline FFN of 6,144 would cost 4.7847 GFLOPs/token.
FFN 5,888 gives 4.6756 GFLOPs/token, 0.0694% above the protocol anchor.
The calibrated model has 1,355,951,880 parameters. The ledger counts
reference training math, while kernel recomputation affects elapsed time.

After the Dual G16 Fast 4K checkpoint, launch
`dense-single-stream-channel-r64-4k-seed42` from scratch. Run 4,000 updates
of the 46,875-step schedule. Keep ClimbMix, BF16, FA3, eight H100s, 2,048
tokens per row, microbatch eight, eight accumulation rounds, seed 42 and
the parent optimizer recipe. Retain the 2K and 4K checkpoints. The first
scheduled full CORE event falls outside the segment.

The [validation launcher](../../launch/train_single_stream_forgetting.py)
logs alpha and beta distributions every 250 steps. Each of the 16 slices
in the local JSON is a reporting interval of 96 contiguous channels. All
channel values enter the histogram, so a slice contains 96 observations
per token. The kernel accumulates the statistics directly. Counts are
promoted to 64 bits before the distributed reduction. W&B reports one
pooled histogram and mean per gate and sublayer as before.
