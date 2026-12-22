# Initial memory and state-dependent Delta writes

[Implementation](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement_delta/__init__.py) · [Triton](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement_delta/kernels.py) · [Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_flat_delta_feedback.py) · [Cost audit](../../evidence/costs/chord-flat-delta-feedback/summary.json)

## Two independent ablations

[Group16-h0](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_delta_group16_h0.json) changes only the initial state of [Group16](2026-12-20-flat-delta-gates.md). The position and memory initially share the normalized post-smear embedding, including its gradient. Each subsequent sublayer produces its own position and memory tensors. There is no extra projection, lookup table or learned scale. All 16 retention gates still start at 0.5 and the Delta edit uses a single full-width key.

[State-dependent Delta](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_delta_feedback.json) starts from [the five-control Delta](2026-12-20-flat-complement-delta.md), with zero initial memory and one retention gate. Let b be the retained memory and u the component of the realized displacement orthogonal to the new position. Each coordinate of b sets the relative cost of editing that coordinate.

    b = βm
    k = u / ‖u‖                     v = ‖u‖
    dᵢ = 1 / (1 + bᵢ² / (mean(b²) + 10⁻¹²))
    m′ = b + η (v − kᵀb) (d ⊙ k) / (kᵀ(d ⊙ k))

The update minimizes ½ Σᵢ (m′ᵢ − bᵢ)² / dᵢ subject to kᵀ(m′ − b) = η(v − kᵀb). This preserves Delta's scalar correction while changing its distribution across channels. The edit can have a component along the new position. As in Delta, a zero or collinear step keeps b. The fused implementation cancels the key normalization and differentiates through the shared mean-square scale. The metric is computed from b and has no persistent covariance state.

## Verification

Both ablations at [3481b10](https://github.com/lululu39/NextTransformer/tree/3481b1007008e5652139644cdb834368e9c1e4f9) preserve the parameter counts of their respective controls. Group16-h0 has 1,357,198,616 parameters and training FLOPs 0.3738% above Dense. State-dependent Delta has 1,356,161,141 parameters and training FLOPs 0.2859% above Dense.

Eight H100 ranks checked the first memory read, shared weights, initial logits and auxiliary AdamW ownership. Against the independent FP64 formula at width 1,536, relative L2 error for the state-dependent forward and backward tensors was below 0.00169 and cosine exceeded 0.9999985. The original Delta kernel matched the archived forward and backward bitwise. Each new model passed a variable-length CORE-22 smoke check with up to 32 examples per task. A subsequent 256-token synthetic FSDP forward and backward gave finite gradients on all 395 trainable tensors.

## Queue and comparisons

The seed-42 Dense protocol retains BF16, 23 layers, width 1,536, FFN 6,144, attention value embeddings, input smear and native zero output projections. Eight H100s each accumulate eight microbatches of eight sequences at context 2,048, giving 1,048,576 tokens per update. The optimizer keeps the original 46,875-step schedule with 40-step warmup and auxiliary peak LR 0.000848528137423857. Each fresh run has a separate three-step smoke check. BPB is evaluated every 250 steps and full CORE-22 at 8,000. The segment boundaries preserve resumable checkpoints.

| Order | Model | Steps | Source |
|---|---|---|---|
| 1 | [Group16-h0](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/7e2425e9) | 0 → 2,000 | 3481b10 |
| 2 | State-dependent Delta | 0 → 2,000 | 3481b10 |
| 3 | [Original Group16](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/31be0805) | 2,000 → 8,000 | 83a1987 |
| 4 | [Diagonal Kalman](2026-12-20-flat-kalman.md) | 0 → 2,000 | 83c73b1 |
| 5 | [Original Complement](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/7fa2ab7c) | 2,000 → 8,000 | f51d5d1 |

The two continuations use their own frozen source trees, full optimizer and RNG states, all eight data cursors and original W&B IDs. Both 2K prefixes are preserved. Group16-h0 started at 23:25 Beijing time on 20 December 2026.

At step 2,000 [Erase](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/c9f597e9) had slightly lower mean training cross-entropy over the last 25 logged points (2.668821 versus 2.669126). Complement had lower BPB at six of eight post-start validation points. Their terminal validation BPBs were 0.80948986 and 0.80948846 respectively. These are effectively tied at this single seed and budget.
