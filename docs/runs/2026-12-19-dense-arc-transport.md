# Arc with parallel transport and arc displacement

Arc is queued after the 24,000-step Chord-flat checkpoint. The [first proposal](2026-12-18-dense-arc-2k.md) stopped before training. The revision retains the position update and replaces the projected chord in velocity memory with the full tangent step, transported along the same geodesic. The comparison with Chord now changes the position rule, the displacement and how previous velocity moves between tangent planes.

## Recurrence

Use the same zero initial velocity, six position-conditioned controls, lookahead and Soft Force as [single-head Chord](../../nexttransformer/methods/chordres_update_soft_force/__init__.py). Split the force along the incoming velocity to get U as before. All inner products below are channel means. Re-normalizing the starting position and projecting v at the start correct BF16 storage drift.

    b = N(h)
    T = U - <U,b> b
    w = v - <v,b> b
    θ = RMS(T)
    h_next = cos(θ) b + sinc(θ) T

    T_parallel = <T,w> w / max(<w,w>, 1e-12)
    m = β w + γ_parallel T_parallel + γ_perp (T - T_parallel)
    v_next = m + <m,T> (cosc(θ) T - sinc(θ) b)

Here sinc(θ) = sin(θ)/θ and cosc(θ) = (cos(θ) − 1)/θ² with limits 1 and −1/2. The position depends on T alone. Parallel transport preserves inner products, so splitting T along w at the start is equivalent to splitting the transported arc along the transported velocity at the end. A full revolution returns to b while retaining an arc of RMS length 2π before gain scaling.

The [Triton kernel](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/nexttransformer/methods/chordres_arc/kernels.py) reuses the same trigonometric coefficients and dot products for both writes. It computes the contraction with m from scalar moments, uses series near zero and follows the specified tangent even at antipodal endpoints. Each token uses one fused forward and one analytic backward. The backward recomputes the geometry from the three input vectors and controls. The recurrent state remains two vectors of width D.

## Fixed-budget verification

The [calibration](../../evidence/costs/chord-arc/chordres_arc.json) reports 4.688197 GFLOPs per token, +0.3381% relative to the Dense anchor, and 1,356,230,306 parameters. The Dense shell, training protocol and seed 42 are unchanged. Each of the 23 layers has width 1,536 and FFN width 6,144.

[Tests](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/tests/test_chordres_arc.py) exercise zero and radial steps, the series boundary, a quarter turn, an antipodal endpoint, a full revolution and a step beyond 2π. The FP64 oracle moves velocity and displacement separately and splits in the endpoint frame. All eight H100s passed the forward and gradient checks. The eight-way FSDP smoke test on 256 synthetic tokens per rank produced finite gradients for all 440 trainable tensors.

| Write kernel, 16,384 rows × 1,536 | Forward, µs | Backward, µs |
| --- | ---: | ---: |
| Chord | 89.25 | 220.40 |
| Original Arc | 93.41 | 221.26 |
| Arc with parallel transport | 91.18 | 186.53 |

The table reports the median across ranks of per-rank medians from 41 interleaved CUDA graph replays per configuration. Two warps per row were fastest for both directions among 1, 2 and 4. The devices were shared with the active Chord-flat training run. These measurements exclude the backbone, read, optimizer and data pipeline.

Across the eight ranks, BF16 outputs and gradients with FP64 reference norm above 0.001 had minimum cosine similarities of 0.99999860 and 0.99999858 respectively. Maximum relative L2 errors were 0.167% and 0.169%. The real CORE scorer exercised all 22 tasks with up to 32 examples per task, 463 distinct input shapes and a maximum sequence length of 2,048. Returning to training mode and running the FSDP forward and backward again produced finite gradients. This was a functional test with initialized weights. The first two test harnesses hit a sample cap too low for 10-shot tasks and an allocator cap too low for the language identification readout. The successful check used the standard 32-example smoke cap and a test-only allocator limit of 15% per device.

## Queued handoff

The owner requested a pause of [Chord-flat](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e3cd477b) after the 24K validation, full CORE-22 and native checkpoint. Verify the model and all eight optimizer, RNG and data shards before removing earlier checkpoints of this run. Preserve the current W&B history and the original 46,875-step schedule for a future continuation from step 24,001.

The queued [Arc revision](https://github.com/lululu39/NextTransformer/commit/b325fef0695601d8b4064706abdba258fa104e08) first runs a three-update smoke test, then starts the independent 2,000-step screen from seed 42. The data order, batch, optimizer, 40-step warmup and original schedule match the [Dense controls](2026-12-18-dense-position-and-flat.md). The 2K stop includes validation and a resumable checkpoint.

## Original Arc continuation to 8K

The original [Arc run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/ff951455) reached 0.810968 periodic validation BPB at 2,000 steps. The owner queued this same run after [Flat-HNorm](2026-12-19-dense-flat-hnorm.md). The continuation uses [the original source and dependency lock](https://github.com/lululu39/NextTransformer/tree/b325fef0695601d8b4064706abdba258fa104e08), the same W&B ID and the original training directory. The display name retains its 2K suffix.

The model and eight checkpoint shards passed SHA256 verification. Each training stream restored its packing buffer and cursor at row 128,000. The first resumed update is 2,001 with the original learning rate multiplier of 1.0. The 46,875-update schedule remains intact. The only queued segment adds 6,000 updates and ends at 8,388,608,000 cumulative input tokens. At 8K the trainer performs periodic validation and full CORE-22, then saves the complete training state and stops for the owner's decision.
