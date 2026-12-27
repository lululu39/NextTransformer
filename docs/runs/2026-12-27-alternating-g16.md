# Alternating G16 Forgetting Residual

[This single-stream control](../../configs/residual/alternating_g16.json) reuses
the [scalar model](2026-12-27-single-stream-forgetting.md) and its shared
Pre-Norm input. Each attention and FFN has independent W of shape 8 × 1,536
and an eight-element bias. W starts at zero and every bias starts at log(99).
The residual stream is divided into 16 contiguous groups of 96 channels.

```text
q = RMSNorm(h)
β = sigmoid(Wq + b)
y = F(q)
group[2k + (block % 2)] = β[k] * h[group] + y[group]    for k = 0..7
other groups             = h[group] + y[group]
```

Blocks and groups use zero-based indices. Both sublayers in block 0 gate
groups 0, 2, …, 14. Block 1 gates 1, 3, …, 15. The final block 22 gates even
groups. The direct identity gradient is preserved on the other eight groups.
The full-width projection can still propagate gradients through any input channel.

The [Triton implementation](../../nexttransformer/methods/alternating_g16/kernels.py)
fuses the eight gate projections with the update. Its backward reduces only
the relevant group for each logit and shares the projected gradients across
the input and parameter reductions. [Checks](../../tests/test_alternating_g16.py)
covered both parities at 257 and 16,384 tokens per rank. Relative L2 error
was below 0.00175 and cosine exceeded 0.9999984 against FP64. Eight-rank
checks also covered matching shared parameters, capped CORE-22, and sharded
backward. The [cost proof](../../evidence/costs/alternating-g16-20261227/alternating_g16.json)
reports 1,356,376,184 parameters and +0.1178% training FLOPs versus the anchor.

## Training and measurements

Start fresh after the scalar run. Keep the 23-layer full-attention Dense
backbone, FFN 6,144, smear, 12 value tables, native zero output initialization,
frozen unused skip coefficients and backout, seed 42, ClimbMix, FA3, BF16,
2,048 context, eight H100s, eight sequences per rank, eight accumulation
rounds, and the 46,875-step Muon and AdamW schedule. The 565,616 gate
parameters use auxiliary AdamW with zero decay and peak LR 0.0008485281374.
Keep the 2K snapshot and the resumable endpoint after full CORE-22 at 8K.

The [instrumented launcher](../../launch/train_single_stream_forgetting.py)
collects [streaming histograms](../../launch/alternating_g16_stats.py) on each
scheduled BPB pass, including step zero. Each of the 46 sites has eight
histograms over the same 41,943,040 inputs. Local files under
`beta/step_XXXXXXXX.json` contain 1,000 bins, means, population standard
deviations and extrema by physical group, along with pooled active-gate
statistics. Site labels follow the previous run's one-based display convention.
Group keys are zero-based. Identity groups are excluded from gate summaries.
W&B receives the pooled histograms and means in `beta/` and `beta_mean/`.

Compare against [published Dense](../../results/runs/dense_full.json) at
the same steps (8K BPB 0.782494, CORE 21.5665). The local and published
protocol and tokenizer match, but prepared-resource manifest hashes differ.
The [scalar run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/3742f5d8)
was stopped at logged step 630. Its nonzero BPB comparison points are steps
250 and 500. No 8K result exists for that control.
