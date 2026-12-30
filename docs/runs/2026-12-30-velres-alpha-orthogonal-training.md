# Orthogonal VelRes training on ClimbMix

[Run 5d61b589](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/5d61b589)
started from scratch at 21:43 Beijing time on 2026-12-30. The parent is
[Simple VelRes + alpha](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/edcf2cf9).
The [design and benchmark report](2026-12-30-velres-alpha-orthogonal.md)
describes the rotation, activation replay and paired measurements.

## Configuration

- [Source and lockfile at 5bd47db](https://github.com/lululu39/NextTransformer/tree/5bd47dbc3396bb11497e26b669531e053833706b)
  with the [formal preset](../../configs/residual/velres_simple_g16_alpha_orthogonal.json).
  Formal admission passed at +0.714% training FLOPs per token versus Dense.
- 23 layers, width 1,536, FFN 6,144 and 1,359,311,519 parameters.
  The only architecture change is a learned orthogonal transform of retained
  velocity at each of the 46 writes. The positions and the new velocity
  contributions bypass the rotation. Per-site diagnostics track Q and all
  gate families. Site 1 receives zero velocity by construction.
- The training path uses the single-stream squared-ReLU replay kernel and
  the upstream exact `--speedups readout` option. Keep this option on resume.
  The attention backend is FA3 with its standard backward. Evaluation keeps
  the original logit cap and independent signed terminal read.
- Seed 42, BF16, eight H100 GPUs, 8 sequences per rank × 2,048 tokens and
  8 accumulation rounds. The global batch is 1,048,576 tokens. The native
  Muon/AdamW schedule spans 46,875 updates (49.152B tokens), with 40 warmup
  steps and 65% warmdown. The A matrices share the other residual parameters'
  AdamW group. ClimbMix order and tokenizer match the parent.
- BPB runs every 250 updates. Full CORE-22 is scheduled at 8K, 16K, 24K, 32K,
  40K and 46,875. The rolling checkpoint interval is 500 updates with two
  retained, alongside the 2K snapshot and regular 5K checkpoints.

## Verification and startup

Before launch, a fixed full-batch comparison of the old implementation
and both optimizations used nonzero branch weights, nonidentity rotations
and the native optimizer. With the deterministic FA3 backward used in
that isolated check, all 64 microbatch losses, 308 gradient tensors and
308 parameter changes were identical. With standard FA3 backward, the
relative L2 difference of all gradients was 4.73e-6 across versions
and 5.22e-6 for two executions of the old version.

On the training data, initial validation BPB (3.168741714124218),
first-update CE (10.397693648934364) and gradient norm (0.4079785943031311)
matched the parent. All 46 rotations started at identity. All ranks
recorded nine fused-loss calls including DDP warmup. At update 10 the
training log recorded 572,269 tokens/s, 34.04% theoretical MFU and
39.04 GiB of peak allocated memory per GPU. This is a startup sample.
