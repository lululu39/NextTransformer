# Single-stream Delta with the full branch output

Run [memres_single_raw](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/configs/residual/memres_single_raw.json) after [G16-Momentum and G16-Add](2026-12-23-memres-g16-additive.md). This is a fresh control for the [original single stream](2026-12-23-memres-single.md). That [run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/3f0c792e) reported a gradient norm of 8.59e16 at its last logged update (100), then stopped on a nonfinite norm before the first scheduled validation during training.

The old observation was the component of U orthogonal to h + U. Its tied target made the squared norm of h nonincreasing in exact arithmetic for sigmoid write rates. Use the full branch output U directly as the observation at all 46 sublayers.

```text
U = Branch(RMSNorm(h))
h_next = h + eta(h) (U - proj_U(h))
```

There is one D-vector per token, a single token-dependent write rate initialized at 0.5 and no explicit retention gate. As in the original trial, the branch output projections start at zero. A zero direction has no well-defined normalized key. The [reference and Triton implementation](https://github.com/lululu39/NextTransformer/tree/37da625975ff230da017a1462952e85eca8ac77c/nexttransformer/methods/memres_single_raw/) define the projection as zero there and propagate the gradient of the direct eta U term. The projection is discontinuous at zero. Very small nonzero displacements can have large gradients. There is no new damping, normalization, learning-rate change or clipping.

## Checks and training

All 307 parameter tensors, initial logits and optimizer groups matched the original single stream. The [tests](https://github.com/lululu39/NextTransformer/blob/37da625975ff230da017a1462952e85eca8ac77c/tests/test_memres_single_raw.py) checked forward and backward against an independent FP64 unit-key calculation at ordinary and small displacements, the zero-force convention, and a parallel update that increases the hidden norm. Eight H100s passed capped CORE-22 with 463 input shapes, followed by a synthetic FSDP backward with finite gradients on all 304 trainable tensors. All 46 output projections received gradients. [Calibration](../../evidence/costs/memres-single-raw/summary.json) reports 1,355,881,316 parameters and +0.07546% training FLOPs against the Dense anchor.

Use the same locked environment, ClimbMix order, tokenizer, seed 42, BF16, 8 H100s, microbatch 8, eight accumulation steps and 2,048-token context as the original trial. The 23-layer backbone, width 1,536, FFN width 6,144 and native 46,875-step Muon and AdamW schedule remain fixed. Warm up for 40 steps and retain the auxiliary AdamW peak of 0.000848528137423857. The controller runs a separate three-step real-data smoke check with W&B disabled, then starts `dense-MemRes-Single-Raw-NoForget-2k-seed42` from scratch. Evaluate validation BPB every 250 steps and checkpoint every 500. Stop at 2,000 steps (2,097,152,000 input tokens) with a complete resumable checkpoint. No full CORE event is due in this segment.

## Queue update

Cancelled on 23 December 2026 before the queued real-data smoke check or training began. The bounded implementation checks above are the only results. The [Momentum continuation](2026-12-23-memres-g16-additive.md) and the original G16-Add segment remain in the queue.
