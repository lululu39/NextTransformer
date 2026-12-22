# Kalman Delta across depth

[Reference](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_kalman_iso/__init__.py) · [Fused Triton forward and backward](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_kalman_iso/kernels.py) · [Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_flat_kalman.py) · [Cost audit](../../evidence/costs/chord-flat-kalman/summary.json)

Implemented and checked at [83c73b1](https://github.com/lululu39/NextTransformer/tree/83c73b1939b027a79acf74f300fe70f59399a114). The isotropic run completed 2K and the diagonal model was subsequently queued.

## Recurrence

Both plugins keep the [original Delta](2026-12-20-flat-complement-delta.md) position update, lookahead and complementary displacement u. They predict a scalar retention β, process noise Q and observation noise R per token and sublayer. These three controls share the existing memory modulation scale. The other controls are the lookahead and two position steps. This keeps the model size and optimization groups identical across the two variance representations.

    k = u / ‖u‖                      v = ‖u‖
    b = βm                            a = β²p + Q
    g = (a ⊙ k) / (R + Σᵢ aᵢ kᵢ²)
    m′ = b + g (v − dot(k,b))
    p′ = a ⊙ R / (R + a ⊙ I)

- [Isotropic](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_kalman_iso.json) carries one variance p per token and broadcasts it for the gain. I = 1.
- [Diagonal](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_kalman_diag.json) carries D variances. Iᵢ = D kᵢ². Unequal variances can steer the correction away from k, so it need not remain orthogonal to the updated position.

These are depth adaptations of the covariance projections in [Kalman Delta Networks, §4 and Appendix E](https://arxiv.org/pdf/2609.07816#page=7). Both use information scale D for unit keys. This scale applies only to the stored posterior variance. The gain uses the predicted variance before the observation. A zero or collinear displacement (‖u‖ ≤ 10⁻⁶ ‖U‖) skips the observation and returns b and a. The terminal FFN reads m and only writes the position.

Both start at m = 0 and p = 1. Softplus offsets set Q = 0.75 and R = 1 at zero logits, with a floor of 10⁻⁶ on R. Initial β = 0.5 makes the predicted variance 1 and the initial effective write rate 0.5. The scalar noise model in both variants isolates variance granularity. Neither variant constructs a D × D matrix.

## Bounded verification on eight H100s

Both configurations keep width 1,536, 23 layers, FFN 6,144, seed 42, BF16 h and m, and FP32 variance. Each has 1,356,230,306 parameters including 419,738 auxiliary parameters. The auxiliary AdamW peak LR is 0.000848528137423857. The tokenizer, protocol and backbone match the Delta configuration.

| Method | Extra elements per token | Extra bytes per token | FLOPs vs Dense | Forward | Forward + backward |
|---|---:|---:|---:|---:|---:|
| Delta | 1,536 | 3,072 | +0.2400% | 87.6 µs | 330.8 µs |
| Isotropic | 1,537 | 3,076 | +0.2608% | 92.7 µs | 358.9 µs |
| Diagonal | 3,072 | 9,216 | +0.3178% | 124.9 µs | 518.0 µs |

Bytes cover the extra state carried from one sublayer to the next, excluding h and saved training activations. Timings cover one residual read and write, measured at 4 × 2,048 × 1,536 on shared GPUs using 31 interleaved CUDA Graph replays and the median of eight rank medians. At batch 8 the diagonal timings were bimodal under concurrent load. End-to-end training throughput has not been measured.

- The independent FP64 oracle uses an unnormalized observation and a precision update. Maximum relative L2 error was below 0.00169 and minimum cosine exceeded 0.9999985 for the sampled width-1,536 forward and gradient tensors.
- Checks covered a concentrated key, a uniformly distributed key, missing observations, gradient flow from a later mean through the prior variance, and 45 consecutive synthetic nonzero writes. Variances stayed positive.
- Shared weights and initial logits matched Delta. Each model completed a variable-length CORE-22 check with up to 32 examples per task at context 2,048, followed by an eight-rank FSDP synthetic forward and backward at 256 tokens per rank. All 395 trainable tensors received finite gradients.

## Isotropic 2K comparison

At 20:49 Beijing time on 20 December 2026, the controller was armed behind [Flat-Delta-Group16](2026-12-20-flat-delta-gates.md). Only the D+1 plugin is scheduled. The controller checks a separate three-step real-data smoke run before starting `dense-Flat-Kalman-Iso-2k-seed42` from scratch at [83c73b1](https://github.com/lululu39/NextTransformer/tree/83c73b1939b027a79acf74f300fe70f59399a114).

The ClimbMix manifest, tokenizer, uv.lock, seed 42, BF16, attention and MLP initialization, optimizer and schedule match [Flat-Complement-Delta](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/3faa35a7). Eight H100s each accumulate eight microbatches of eight sequences at context 2,048 for 1,048,576 tokens per update. Keep the 40-step warmup and original 46,875-step schedule. The segment evaluates BPB every 250 steps and saves a resumable checkpoint at 2,000 updates (2,097,152,000 tokens). The first full CORE milestone lies beyond this segment.

[Isotropic Kalman](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/7ec7f9f7) completed step 2,000 at 23:24 Beijing time on 20 December with validation BPB 0.809007. The [follow-up queue](2026-12-20-flat-delta-feedback.md) includes Diagonal Kalman with the same source, budget and protocol.
