# One lookahead normalization in MemRes-D

[Config](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_group16_single_norm.json) · [Plugin](https://github.com/lululu39/NextTransformer/tree/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_group16_single_norm) · [Read kernel](../../nexttransformer/methods/chordres_flat/kernels.py) · [Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_flat_single_norm.py) · [Cost](../../evidence/costs/chord-flat-group16-single-norm/chordres_flat_group16_single_norm.json)

## Paired comparison

The control is [MemRes-D-NoSoftNorm](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/6a9c3664). Both methods pass the unnormalized attention or FFN output to the Group16 Delta position update. The ablation changes how the branch input is formed at all 46 sites, including the last FFN.

    r = float32(h) + μ float32(m)
    q = BF16(r / sqrt(max(mean(r²), 10⁻¹²)))

    NoSoftNorm input    RMSNorm(q)
    SingleNorm input    q

The Triton specialization drops the second inverse RMS, its derivative and the intermediate rounding of the adjoint. The reference path follows the same rule. Both retain the separate normalization of h for token-dependent controls, the embedding and post-smear normalization, attention QK normalization, and the final LM head normalization. Each model has 1,357,198,616 parameters. Training FLOPs above the Dense anchor are 0.3568% for the control and 0.3401% for the ablation.

A read-only measurement of the control at 1,000 steps compared the two BF16 branch inputs at matched pre-read states on 64 development sequences. Across 6,029,312 token-sublayer observations, 20 had at least one changed coordinate, all at the final FFN. The comparison held upstream activations fixed. The training run tests the effect of changing the forward and backward paths together.

## Verification and schedule

Eight H100 ranks checked both the 20-control and three-control reads, including near-zero inputs. The maximum relative L2 error for sampled width-1,536 outputs and gradients against an independent FP64 reference was below 0.00167, with minimum cosine above 0.9999986. The default two-normalization kernel matched the archived outputs and gradients bitwise for 3, 6, 20, 22 and 23 controls. All initial weights, control outputs and initial paired logits matched. The 22-task CORE check used up to 32 examples per task and context 2,048. A subsequent synthetic FSDP backward at 256 tokens per rank gave finite gradients for all 395 trainable tensors.

Queued at 17:38 Beijing time on 21 December after [MemRes-CD](2026-12-21-group16-norm-dual.md). A three-step data smoke check precedes the fresh run `dense-MemRes-D-SingleNorm-2k-seed42` at [c9db6a0](https://github.com/lululu39/NextTransformer/tree/c9db6a0d6cc885fd0aabd91e5685fc0755ead2ef).

The ClimbMix order, tokenizer, uv.lock, BF16, seed 42 and native optimizer match the control. Eight H100s accumulate eight microbatches per rank of eight sequences of length 2,048. Keep the 40-step warmup, 46,875-step LR schedule and auxiliary peak LR of 0.000848528137423857. Validate BPB every 250 steps and save a resumable checkpoint at 2,000 updates (2,097,152,000 tokens). Full CORE starts at 8K.
