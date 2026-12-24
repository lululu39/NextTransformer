# VelRes A+B with relative lookahead

Run [the relative lookahead ablation](../../configs/residual/velres_ab_relative_mu.json) from scratch after the [A+B and B-only 8K queue](2026-12-24-velres-readout-8k.md). Compare against the first 4,000 steps of [A+B, run 2833bfe6](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/2833bfe6).

## What changes

At all 46 sublayers, the signed token-dependent lookahead coefficient μ now controls the relative magnitude of the velocity term. With nonzero states above the numerical floors, multiplying the incoming velocity by a positive scalar leaves the branch input unchanged.

```text
s = RMS(h) / RMS(v)
q = RMSNorm(h + μ(h) s v)
```

Compute one ratio per token over all 1,536 channels. Set the offset to zero if either state has zero norm. For numerical stability the ratio uses a floor of 1e-12 on each mean square. Reuse the position mean square from the control projection. The Triton read and fused backward include the derivatives of both RMS factors.

The 16 retention gates, displacement decomposition and learned soft projection λ still use the original states. The final readout still computes RMSNorm(h_final + γ(h) v_in) using the unscaled incoming velocity and the existing final RMSNorm. The model has the same 1,357,269,319 parameters as A+B. The [fixed-shape audit](../../evidence/costs/velres-relative-mu-20261224/velres_ab_relative_mu.json) measures +0.3388% FLOPs against the anchor, compared with +0.3284% for A+B.

## Run and checks

Use the A+B training recipe with seed 42, BF16, FA3, 23 blocks, width 1,536, FFN width 6,144, all 12 attention value tables and identical ClimbMix packing. Run 8 devices, 8 sequences of 2,048 tokens per device and 8 accumulation rounds. Each update consumes 1,048,576 tokens. Keep the 46,875-step Muon and AdamW schedule, the 40-step warmup and the original validation interval of 250 updates. End the segment after validation and a complete checkpoint at 4,000 updates (4,194,304,000 tokens). The first scheduled CORE-22 point is 8,000.

The [tests](../../tests/test_velres_relative_mu.py) check invariance, zero velocity, independent double-precision gradients, and split versus fused backward. The eight-rank preflight matched the 399 initial parameter tensors, optimizer groups and initial logits of A+B. It also exercised the variable-length scorer on all 22 tasks with up to 32 examples each and a subsequent FSDP backward. The queue includes a separate untracked three-update smoke check before the fresh run.
