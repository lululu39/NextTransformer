# Flat Chord without velocity

Run a fresh 2,000-update Dense comparison after velocity-first Chord and before Arc. The paired [Chord-flat control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e3cd477b) reached 0.810270 periodic BPB at this budget. Removing v also removes the preview and the two directional splits. The surviving position step is token-dependent and has the same parameterization as [C](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/b2b05a48).

    h0 = N(smear(embedding))
    q = N(h)
    alpha = softplus(b + s * W RMSNorm(h))
    z = Branch(q)
    h_next = h + alpha * z / sqrt(mean(z^2) + 0.05^2)

The stored h is unconstrained after each write. The branch read retains Flat's FP32 normalization, BF16 rounding and native input norm. At initialization alpha is 0.05, s is 0.01 and W is zero. A fused BF16 kernel implements each read and each write. The backward pass recomputes the soft denominator and passes the residual gradient through unchanged.

## Comparison and controls

- Compare to Chord-flat to measure the joint effect of the velocity stream and its read/write paths with no spherical retraction.
- Compare to C for the effect of normalizing the stored position without velocity. C's stored position is already normalized, so it only uses the native pre-norm on read.
- Compare to Standard Residual for the combined effect of Soft Force and the dynamic step. The official Dense baseline also uses learned per-block residual and input mixing and midpoint backout.

The model uses the fixed 23-layer shell, width 1536, FFN 6144, native VE, smear, zero branch projections, BF16, the same ClimbMix order and seed 42. The [calibration](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/configs/residual/chordres_flat_no_velocity.json) gives 1,355,881,316 parameters and +0.102% relative to the compute anchor. Keep native Muon and AdamW, the 40-step warmup and 46,875-step schedule. Eight H100s each process 8 rows of 2,048 tokens with accumulation 8. The stop at 2,097,152,000 tokens includes validation and a resumable checkpoint.

## Verification

[GPU checks](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/tests/test_chordres_flat_no_velocity.py) on every rank matched the read, step and output of Flat with zero incoming velocity bitwise for synthetic ordinary and terminal sites. The derivative checks cover zero, tiny and typical branch outputs. The eight-way FSDP synthetic forward and backward with 256 tokens per rank had finite gradients for all 304 trainable tensors. The queue gates the fresh training run on its own three-step native smoke test.

## Result

At 2,000 updates, [Flat without velocity](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/b2b7fbf8) reached 0.816728 periodic validation BPB. [Chord-flat](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e3cd477b) reached 0.810270 at the same step, a reduction of 0.006458 with velocity and its associated read and write controls. This comparison covers one seed and the first 2.097B tokens.
