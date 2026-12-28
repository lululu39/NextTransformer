# Single-stream G16 with uniform 0.99 retention

The [uniform preset](../../configs/residual/single_stream_g16_uniform.json)
uses the [scalar control's initialization](2026-12-27-single-stream-forgetting.md)
for all 16 independent gates at each of the 46 residual sites. All weights
start at zero and all biases at log(99). Full-width token conditioning,
grouped skip updates, ordinary gradients, Triton kernels and logging match
the [four-band run](2026-12-28-single-stream-g16.md). The step-zero logits
match the scalar control. With zero branch outputs the initial retained
fraction before the final norm is approximately 0.99^46, ignoring BF16 rounding.

Run `dense-single-stream-g16-uniform099-8k-seed42` from scratch for 8,000
updates of the 46,875-step Muon and AdamW schedule with seed 42, BF16, FA3,
ClimbMix and 2,048-token context. Use eight H100s, microbatch 8 and eight
accumulation rounds. Preserve 250-step BPB validation, per-group histograms,
the 2K checkpoint and the resumable 8K endpoint with CORE-22. The
[cost proof](../../evidence/costs/single-stream-g16-uniform-20261228/single_stream_g16_uniform.json)
retains 1,356,941,800 parameters and the four-band compute budget.
