# Three independent MemRes-D SingleNorm comparisons

[SingleNorm control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e8023da3) · [Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_single_norm_variants.py) · [Cost audits](../../evidence/costs/chord-flat-single-norm-verified/summary.json) · [Training revision](https://github.com/lululu39/NextTransformer/tree/bf27e2779588ceb61ecb643d5a18d84d12fd3c3e)

Each run changes one part of [SingleNorm](2026-12-21-group16-single-read.md). All keep the unnormalized branch output, one normalized lookahead, both position gains, the complementary displacement and the full-width Delta correction. The last FFN uses the original three-control read and position-only write.

| Order | Model | Change from SingleNorm | Parameters | Training FLOPs vs Dense |
|---|---|---|---:|---:|
| 1 | [Local-G16](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_single_norm_local.json) | Each retention gate sees its 96 input channels | 1,356,161,816 | +0.2188% |
| 2 | [Bias-G16](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_single_norm_bias.json) | Initialize the full-input gates at four retention rates | 1,357,198,616 | +0.3401% |
| 3 | [H0-G16](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_single_norm_h0.json) | Start memory at the normalized post-smear position | 1,357,198,616 | +0.3406% |

## Details

[Local](https://github.com/lululu39/NextTransformer/tree/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_single_norm_local) uses the following map independently on each contiguous group g. The normalization denominator is local so changing a different group cannot affect this gate.

    β_g = sigmoid(b_g + s_m dot(w_g, h_g) / sqrt(mean(h_g²) + 10⁻⁶))

The other four dynamic controls use the full position. The [Triton read](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_single_norm_local/kernels.py) packs all 16 disjoint weight segments into one D-wide row. It returns the same 20 controls and reuses the existing full-width write. The packed weight-gradient reduction uses two BF16 limbs and FP32 accumulation. Each of the 45 memory writes saves 15D weights, for a total reduction of 1,036,800. Local has 351,248 auxiliary parameters.

[Bias](https://github.com/lululu39/NextTransformer/tree/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_single_norm_bias) sets the learnable initial retention logits to logit(0.2), logit(0.4), logit(0.6) and logit(0.8) on four consecutive groups each. The injection logit stays at zero. [H0](https://github.com/lululu39/NextTransformer/tree/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_single_norm_h0) shares the initial representation and its gradient between position and memory. Both keep all 16 full-width retention projections. Local and Bias use zero initial memory. Local and H0 start all retention rates at 0.5.

## Verification

A single-group perturbation changed only its own retention gate. The other four controls and the lookahead matched the full-input implementation with shared weights. The local forward and backward at width 1,536 matched the independent FP64 definition with maximum relative L2 error below 0.00167 and minimum cosine above 0.9999986 on the sampled tensors. Tests covered zero groups, unequal scales, noncontiguous inputs, parameter gradients for all 16 weight segments, and the final FFN. The full models matched the control's initial logits. Checks verified the gate initializations and the first actual memory read. All three passed variable-length CORE checks with up to 32 examples per task on 22 tasks, followed by an eight-H100 FSDP forward and backward on 256 synthetic tokens per rank. All 395 trainable tensors received finite gradients in each model.

| Residual read and write | SingleNorm | Local-G16 |
|---|---:|---:|
| Forward, B8 | 277.0 µs | 157.5 µs |
| Forward and backward, B8 | 854.5 µs | 643.6 µs |
| Forward and backward, B4 | 480.1 µs | 361.9 µs |

These timings use 2,048 tokens per sequence and width 1,536. They are medians over eight rank medians from 31 interleaved CUDA Graph replays on shared H100s. The 24.7% reduction at B8 measures the residual module only. End-to-end training throughput is pending.

## Queue

Armed at 19:55 Beijing time on 21 December 2026 after SingleNorm. A separate three-step real-data check precedes each fresh run. The run names are `dense-MemRes-D-Local-G16-2k-seed42`, `dense-MemRes-D-Bias-G16-2k-seed42` and `dense-MemRes-D-H0-G16-2k-seed42`.

The comparisons retain SingleNorm's ClimbMix manifest and order, tokenizer, dependency lock, seed 42, BF16, 23 layers, FFN width 6,144, native optimizers and auxiliary AdamW peak LR 0.000848528137423857. Eight H100s each accumulate eight microbatches of eight sequences of length 2,048. Retain the 40-step warmup and 46,875-step schedule. Validate BPB every 250 steps, then save a resumable checkpoint at step 2,000 (2,097,152,000 input tokens). The first full CORE milestone is 8K.
