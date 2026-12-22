# Two gate ablations for Flat Delta

Both experiments start from [Flat-Complement-Delta](2026-12-20-flat-complement-delta.md). The [original run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/3faa35a7) completed 2,000 updates at 0.809671 validation BPB. The variants are independent. They retain one extra D-dimensional memory per token, the same lookahead, the full-width step U and the same global prediction.

    x = h + U
    u = U − proj_x(U)
    k = u / ‖u‖
    v = ‖u‖
    b = βm
    Delta           m′ = b + η (v − dot(k,b)) k

If ‖u‖ ≤ 10⁻⁶ ‖U‖, retain b without a directional edit. Only the first 45 sublayers write memory. The last FFN reads memory and updates the position.

## Independent erase and write

[Flat-Delta-Erase](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_delta_erase.json) replaces the single update rate with two scalar rates. The decay β remains scalar. This isolates the effect of sharing the two decisions in the original update.

    m′ = b + (η_write v − η_erase dot(k,b)) k

Both logits start at zero. The kernel evaluates the original gain plus the difference of the write and erase rates to preserve the tied initialization. The erase gate changes only the old component along k. The write gate controls the new contribution along k.

## Grouped retention

[Flat-Delta-Group16](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_delta_group16.json) replaces β with 16 independent retention rates. The edit still uses one shared η.

    b_g = β_g m_g                 for 16 contiguous groups of 96 channels
    b = concatenate(b_1, …, b_16)
    m′ = b + η (v − dot(k,b)) k

Every rate sees the full h. There is one key, one dot product against the retained memory and one correction across all 1,536 channels. The 20 control rows keep the original five rows in place and append 15 retention logits. The [backward pass](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_delta_group16/kernels.py) splits the 20 rows into 16 and four for Flat's two-limb gradient reduction. The [fused write](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement_delta/kernels.py) computes per-group retention gradients while preserving the global reduction order.

## Cost and verification

| Method | Controls | Parameters | Training FLOPs per token vs Dense | Forward | Forward + backward |
|---|---:|---:|---:|---:|---:|
| Delta | 5 | 1,356,161,141 | +0.2400% | 154.8 µs | 603.0 µs |
| Erase | 6 | 1,356,230,306 | +0.2489% | 160.4 µs | 615.4 µs |
| Group16 | 20 | 1,357,198,616 | +0.3734% | 282.5 µs | 882.1 µs |

[Theoretical audits](../../evidence/costs/chord-flat-delta-gates/summary.json) use 23 layers, width 1,536 and FFN 6,144. Timing covers one residual read and write at 8 × 2,048 × 1,536. These are medians of eight rank medians over 31 interleaved CUDA Graph replays on shared H100s. Attention, FFN and the optimizer are excluded.

[Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_flat_delta_gates.py) checked the independent gate limits, all 16 retention groups, initialization and projection gradients. The shared kernel's original Delta path matched the archived forward and backward bitwise. With gates initialized to 0.5 both variants matched the control's residual outputs bitwise on paired inputs. At width 1,536 the largest relative L2 error against the independent FP64 oracle was below 0.00169 and the smallest cosine exceeded 0.9999985. Each model matched the control's shared weights and initial logits. Each passed the capped CORE-22 check (up to 32 examples per task) followed by an eight-rank FSDP forward and backward with finite gradients for all 395 trainable tensors.

## Queue

Queued at 18:32 Beijing time on 20 December 2026 behind [Flat-TTT-MLP](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/c2cb6113). Both use [83a1987](https://github.com/lululu39/NextTransformer/tree/83a19871957c625a627aa0689c539d5ac05fd62c). Each gets its own three-step real-data smoke check before starting from seed 42.

1. `dense-Flat-Delta-Erase-2k-seed42`
2. `dense-Flat-Delta-Group16-2k-seed42`

The ClimbMix manifest, tokenizer, uv.lock, BF16 configuration and optimizer groups match the Delta control. The new gate weights and biases start at zero and use the existing auxiliary AdamW group at peak LR 0.000848528137423857. Eight H100s accumulate eight microbatches each with eight sequences of 2,048 tokens. Keep the 40-step warmup and 46,875-step schedule. Evaluate BPB every 250 steps and stop each run at 2,000 updates with a resumable checkpoint (2,097,152,000 input tokens). The first full CORE milestone is outside the segment.
