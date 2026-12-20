# Chord-flat with unit-RMS position and free update memory

[Flat-HNorm](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/configs/residual/chordres_flat_hnorm.json) changes one line of [Chord-flat](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e3cd477b). Normalize the position after every attention and FFN update. The six token-dependent controls, zero initial velocity, actual-RMS lookahead and Soft Force stay the same. Both splits use the incoming ambient v.

    q = N(h + μv)
    z = Branch(q)
    f = z / sqrt(mean(z²) + 0.05²)
    U = α_parallel f_parallel + α_perp f_perp
    h_next = N(h + U)
    v_next = βv + γ_parallel U_parallel + γ_perp U_perp

The velocity write receives U before normalization. Even a purely radial update can enter memory when the stored position does not change. No tangent projection or transport applies to v. The terminal FFN only writes h. The [shared Triton write](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/nexttransformer/methods/chordres_position_only/kernels.py) normalizes in FP32 before BF16 storage and applies the normalization derivative only to the position path.

## Comparison and budget

The owner requested the next Dense 2K experiment after [Arc-exp-force](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a76fcb27). The paired Flat control reached periodic validation BPB 0.810270 at 2,000 updates. The contrast isolates position normalization conditional on Flat's free update memory. A comparison with standard Chord would also change the memory input and projection rule.

The screen starts from seed 42 with the same ClimbMix order, 23 layers, width 1,536, FFN 6,144, native attention VE, smear, BF16 and Muon + AdamW groups. Each of eight H100s uses eight microbatches of eight rows of 2,048 tokens. The native 46,875-update schedule and 40-step warmup continue unchanged through the 2K stop at 2,097,152,000 tokens. The first full CORE evaluation is scheduled at 8K. A separate three-update real-data check gates the fresh training run.

## Verification

The [fixed-shape audit](../../evidence/costs/chord-flat-hnorm/chordres_flat_hnorm.json) gives 1,356,230,306 parameters and 4.683417 GFLOPs/token, +0.2358% relative to the Dense anchor and +0.0166% relative to Flat. Re-auditing all six methods that share source confirmed unchanged configurations and exact prior FLOP counts. Their original cost records remain available.

On all eight ranks, [GPU tests](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/tests/test_chord_dense_ablations.py) verified bitwise equality of the two velocity outputs and their velocity-only VJPs for the same local inputs, including a radial impulse. The fused write compared with FP64 gave cosine above 0.999998 for outputs and gradients. All 443 initial parameter tensors and the initial logits on a synthetic input matched Flat exactly. A bounded CORE smoke check covered all 22 tasks (up to 32 examples each), 463 input shapes and context up to 2,048. The following eight-way FSDP forward and backward on 256 synthetic tokens per rank produced finite gradients for all 440 trainable tensors.
