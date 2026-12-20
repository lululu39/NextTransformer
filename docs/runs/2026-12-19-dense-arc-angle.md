# Explicit angle and direction in Arc

This 2K screen pairs [Arc-angle](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/configs/residual/chordres_arc_angle.json) with [Arc](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/ff951455), which reached periodic BPB 0.810968 at update 2,000. Both start from scratch with seed 42, the same ClimbMix order, BF16, width 1,536, 23 layers, FFN 6,144, VE and smear. Eight H100s process eight rows of 2,048 tokens per rank and eight accumulation microbatches. The native 46,875-step schedule with 40 warmup updates is unchanged. Stop at 2,097,152,000 tokens after validation and a resumable checkpoint.

## Matched six-control write

Both methods use the same lookahead, force branch, zero v0, and [parallel transport](2026-12-19-dense-arc-transport.md). The position controls are now a target angle θ (softplus) and log gain κ. The remaining four controls are μ, β and the two independent velocity gains. For raw branch output z and position b of unit RMS, split z along the incoming v and use the starting tangent plane.

    D = P_b(exp(κ) z_parallel + z_perp)
    T = θ D / sqrt(mean(D²) + 0.05²)
    a = RMS(T)
    h_next = cos(a) b + sinc(a) T

Apply Soft Force once, after projection and directional weighting. At strong signal the turn approaches θ radians. At zero force there is no turn and the tangent derivative has scale θ/0.05. This smooth attenuation preserves some magnitude dependence at weak signal. Both the rotation and the velocity write use the realized T. Transport follows the same full arc. The residual state stays at two width-D vectors.

The target angle starts at 0.05 and κ at zero, giving unit directional gain. Only the second position bias at each of the 46 sites changes at initialization. The common read packs softplus(κ) in the old second step slot. The [fused write](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/nexttransformer/methods/chordres_arc/kernels.py) obtains exp(κ) − 1 as exp(softplus(κ)) − 2. It reuses the same contractions for angle normalization and transport. The original Arc path is a separate compile-time specialization.

## Verification

Both fixed-shape proofs give 1,356,230,306 parameters. The [angle proof](../../evidence/costs/chord-arc-angle/chordres_arc_angle.json) is +0.3351% relative to the Dense anchor. Re-auditing Arc with the shared source reproduced its original FLOPs exactly (+0.3381%). The historical proof and run remain pinned to the earlier revision.

The [eight-rank checks](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/tests/test_chordres_arc.py) include zero and radial forces, the direction bias, large rotations, an endpoint-frame FP64 oracle and gradients. For reference norms above 0.001, the minimum BF16 cosines were 0.9999986 for outputs and 0.9999985 for gradients, with maximum relative L2 errors below 0.17%. A capped CORE-22 check (up to 32 examples per task) exercised 463 input shapes including 2,048 tokens, followed by an eight-way FSDP backward on 256 synthetic tokens per rank with all 440 trainable gradients finite.

At 16,384 rows × 1,536, the paired median forward/backward write times were 92.32/175.89 µs for Arc-angle and 92.03/188.96 µs for Arc. Both used two warps per row in each direction for consistent reduction order when recomputing the write. Measurements use 41 interleaved CUDA graph replays and the median across eight rank medians. End-to-end throughput also includes the backbone, read, data loading and optimizer.

## Training record

The [fresh 2K run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/7a03f8a7) started at 12:02 Beijing time on December 19, 2026 from [1324edf](https://github.com/lululu39/NextTransformer/commit/1324edfce16e60eb29615220b073fb31f18ade2a) after a separate three-update full-batch check. All eight ranks verified that only the 46 κ bias entries differed at initialization. Initial validation BPB (3.1687417141), first-update CE (10.39769365) and gradient norm (0.42128938) match the original Arc run. Both use the same data manifest, tokenizer, optimizer and evaluation schedule.
