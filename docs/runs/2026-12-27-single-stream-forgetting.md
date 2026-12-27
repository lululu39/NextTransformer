# Single-stream Forgetting Residual

The [Dense preset](../../configs/residual/single_stream_forgetting.json) changes
the skip path of [Standard Residual](../../configs/residual/residual_standard.json).
Each attention and FFN sublayer has a separate vector and bias.

```text
q = RMSNorm(h)
β = sigmoid(wᵀq + b)
h_next = β h + F(q)
```

The gate and branch share the same normalized tensor. There is no velocity or
extra output scale. The native residual and x0 coefficients and backout are
frozen and unused. The final RMSNorm and LM head are unchanged. The 46 vectors
start at zero and each bias starts at log(99), so each initial gate is 0.99.
With the native zero output projections the skip path initially multiplies h
by 0.99 at every sublayer, or approximately 0.630 over 46 updates before the
final normalization, ignoring BF16 rounding.

The [implementation](../../nexttransformer/methods/single_stream_forgetting/__init__.py)
uses a [Triton kernel](../../nexttransformer/methods/single_stream_forgetting/kernels.py)
for the gate and skip update. It computes the dot product, sigmoid and addition
in FP32, then writes the BF16 state. The backward returns the branch gradient
unchanged and reduces FP32 gate gradients in tiles. There are 70,702 new
auxiliary AdamW parameters (peak LR 0.0008485281374, zero weight decay).
The [cost proof](../../evidence/costs/single-stream-forgetting-20261227/single_stream_forgetting.json)
counts 1,355,881,270 parameters and a +0.0573% gap to the anchor.

## Comparison

After Adaptive Retention, run three untracked smoke updates and start a fresh
8,000-update prefix before the queued β = 0 and MoE controls. Use seed 42,
ClimbMix, 23 layers, width 1,536, FFN 6,144, full causal attention, native
smear and 12 value tables, BF16, FA3, eight H100s, eight 2,048-token sequences
per rank with eight accumulation rounds. Keep the 46,875-step Muon and AdamW
schedule. Retain the 2K checkpoint and the resumable 8K endpoint.

| Published comparison | 2K BPB | 8K BPB | 8K CORE × 100 |
|---|---:|---:|---:|
| [Vanilla, Standard Residual](../../results/runs/residual_standard.json) | 0.823394 | 0.791076 | 19.633 |
| [Dense Baseline](../../results/runs/dense_full.json) | 0.812504 | 0.782494 | 21.566 |

Both published records match the protocol, seed, backbone shape and tokenizer.
Dense retains native skip scaling, x0 and backout. The local prepared-resource
manifest hash differs from the published hashes, as in the [earlier local
check](2026-11-23-official-standard-residual-reproduction.md). Report these
as published comparisons. Small differences can reflect execution differences.

## Gate measurements

Run the [instrumented launcher](../../launch/train_single_stream_forgetting.py)
with the native training arguments. At step 0 and every 250 updates, hooks
capture the actual unrounded FP32 gates over the 41,943,040 BPB validation
inputs. All ranks reduce the statistics. No additional model pass is needed.
Each file under `beta/step_XXXXXXXX.json` contains mean, population standard
deviation, minimum, maximum and 1,000 equal-width bin counts on [0, 1] for
`attn_01` through `attn_23` and `ffn_01` through `ffn_23`. W&B receives the
per-site means in `beta_mean/` and 500-bin histograms in `beta/` on the same
validation steps. Training and CORE run without these hooks.

Eight-rank preflight matched all 169 shared parameter tensors and their
optimizer groups against Standard Residual. The fused update and gradients
had relative L2 errors below 0.00173 and cosine above 0.9999985 versus FP64
at 257 and 16,384 rows per rank. Checks also covered the shared branch input,
the initial gate and its distribution, the 22-task capped CORE pass and a
subsequent fully sharded backward pass. Full CORE runs at update 8,000.
