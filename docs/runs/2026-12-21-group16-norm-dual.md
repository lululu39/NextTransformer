# MemRes-D without SoftNorm and combined MemRes-CD

Two independent Dense comparisons at [8d7e171](https://github.com/lululu39/NextTransformer/tree/8d7e171bae0f8bbc406a1ea68e20df66d1b84eaa). Both keep 16 retention gates, zero initial memory, normalized lookahead, the two directional position steps, and a position-only final FFN.

## MemRes-D without SoftNorm

[Config](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_group16_no_softnorm.json) · [Reference](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement_delta/__init__.py) · [Triton](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement_delta/kernels.py)

Start from [Delta-Group16](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/31be0805) at 0.808046 validation BPB after 2K. For each attention and FFN including the terminal FFN, use the unscaled branch output F = z in place of z / sqrt(mean(z²) + 0.05²). This preserves the input normalization, complementary observation u, scalar prediction-error correction, and zero-initialized branch output projections. At z = 0 the force Jacobian becomes I instead of 20I. The LR and position gains are unchanged.

This control differs from [Group16-Raw](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a3219895), which retained SoftNorm and removed the displacement projection. That run finished with 0.808893 validation BPB at 2K, above the original Group16 at all eight nonzero validation points.

## MemRes-CD

[Config](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_group16_dual.json) · [Reference](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement/__init__.py) · [Triton](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement/kernels.py)

Starting from [Complement-Group16](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/98d07756) at 0.808065 BPB, retain SoftNorm and both directional memory gains. The two learned corrections use the same candidate c. The new η logit uses a zero-initialized full-width projection and bias, and shares the memory modulation scale. Both λ and η start at 0.5.

    x = h + U
    u = U − proj_x(U)
    c = β_group ⊙ m + γ_parallel U_parallel + γ_perp U_perp
    m_next = c − λ proj_x(c) + η proj_u(U − c)

Only the Delta correction is skipped if ‖u‖ ≤ 10⁻⁶ ‖U‖. The two projection axes are orthogonal in real arithmetic. The last FFN uses neither correction.

## Verification and schedule

[Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_flat_norm_dual.py) · [Cost audit](../../evidence/costs/chord-flat-group16-norm-dual/summary.json)

| Model | Parameters | Training FLOPs above Dense | Auxiliary parameters |
|---|---:|---:|---:|
| MemRes-D-NoSoftNorm | 1,357,198,616 | 0.3568% | 1,388,048 |
| MemRes-CD | 1,357,406,111 | 0.4621% | 1,595,543 |

Eight H100 ranks checked forward and backward against an independent FP64 oracle. The largest relative L2 error was below 0.00169 and the minimum cosine exceeded 0.9999985 for the sampled full-width writes. Tests verified raw amplitude propagation through the last FFN, both limiting cases of the combined update, and gradients to both gate rows. Both original fused kernels retained bitwise forward and backward parity. Each model matched its control's shared weights and initial logits and passed variable-length CORE on all 22 tasks with up to 32 examples each. The subsequent synthetic 256-token FSDP backward produced finite gradients for all 395 and 530 trainable tensors respectively.

Queued at 16:35 Beijing time on 21 December 2026. [MemRes-D-NoSoftNorm](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/6a9c3664) launched at 16:36, followed in the queue by MemRes-CD. Each run has a separate three-step real-data check, then starts fresh at seed 42. Both retain BF16, ClimbMix order, tokenizer, uv.lock, 23 layers, width 1,536, FFN width 6,144 and the native optimizer. The auxiliary peak LR is 0.000848528137423857. Eight H100s each accumulate eight microbatches of eight sequences of 2,048 tokens for 1,048,576 tokens per step. Keep the 40-step warmup and 46,875-step schedule. Evaluate BPB every 250 steps and save a resumable checkpoint at 2,000 steps. Full CORE begins at 8K.
