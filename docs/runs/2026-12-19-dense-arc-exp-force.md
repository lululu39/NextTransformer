# Arc with exponential lookahead and force-conditioned angle

This 2,000-update experiment changes two choices together relative to [Arc-angle](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/7a03f8a7), which reached periodic validation BPB 0.811109. It tests their combined effect. Both use the same six token-dependent controls, parameter layout and initialization.

## Read and write

The [exponential read](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/nexttransformer/methods/chordres_arc_exp_force/__init__.py) predicts μ, κ, β and the two velocity gains from h. It advances along μv on the sphere. The signed μ can also move the read backwards. The [write](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/nexttransformer/methods/chordres_arc/kernels.py) predicts the target angle θ from the normalized raw branch output z, using the original angle row, bias and position scale.

    b = N(h)
    w = P_b(v)
    q = Exp_b(μ w)
    z = Branch(q)
    θ = softplus(bias_θ + scale_position W_θ z / sqrt(mean(z²) + 1e-6))
    D = P_b(exp(κ) z_parallel + z_perp)
    T = θ D / sqrt(mean(D²) + 0.05²)
    h_next = Exp_b(T)
    m = β w + γ_parallel T_parallel + γ_perp T_perp
    v_next = Transport(b, T, m)

The branch retains its input RMSNorm and BF16 boundary. Starting-frame projection corrects BF16 storage drift. The target angle starts at 0.05 radians. Its predictor uses the same epsilon as the other control projections. The existing Soft Force attenuation makes zero force a zero turn. The two velocity gains remain independent.

## Verification and budget

The read packs the force predictor once per sublayer. The fused write computes the angle and its force derivative in registers and reduces the parameter gradients in tiles. The reference and kernel paths support terminal and ordinary sublayers. [Tests](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/tests/test_chordres_arc.py) cover both signs of μ, zero velocity, whole and half turns, changing the force at a fixed position, a zero branch, and the complete read/write gradients. The eight-H100 comparison with the FP64 oracle, including the BF16 read boundary, measured minimum output cosine above 0.999998 and gradient cosine above 0.999999. All 22 CORE tasks passed a capped smoke check at up to 32 examples each with 463 input shapes. The subsequent eight-way FSDP backward on 256 synthetic tokens per rank produced finite gradients on all 440 trainable tensors.

The [calibration](../../evidence/costs/chord-arc-exp-force/chordres_arc_exp_force.json) gives 1,356,230,306 parameters and 4.691022 GFLOPs/token (+0.3986% relative to the Dense anchor). The earlier two Arc methods retained their exact FLOP counts after re-auditing the shared write. Median time for a residual read and write with backward at 16,384 rows by 1,536 channels was 714.53 µs versus 623.58 µs for Arc-angle. This excludes the backbone and optimizer. The comparison used 31 interleaved CUDA graph replays per rank and the median of the eight rank medians.

The paired run uses seed 42, the same ClimbMix order, 23 layers, width 1,536, FFN 6,144, native VE and smear, and the registered Muon and AdamW recipe. Each of eight H100s processes eight microbatches of eight 2,048-token rows per update. The stop at 2,097,152,000 input tokens includes validation and a resumable checkpoint. The learning rate schedule still spans 46,875 updates including 40 warmup steps.

## Training record

The [2K run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a76fcb27) started on December 19, 2026 at 13:28 Beijing time from [26e14b2](https://github.com/lululu39/NextTransformer/commit/26e14b243bc9e0a5dc29f5425223df5308d1f2dd). A separate three-update full-batch smoke run compared all 443 initial parameter tensors with Arc-angle on each rank. All matched exactly. In formal training the initial validation BPB (3.1687417141), first-step cross-entropy (10.39769365), gradient norm (0.42128938) and LR multiplier (0.025) also matched the paired run.
