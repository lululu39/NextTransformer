# Signed VelRes on the 4.7B MoE track

Queue [MoE VelRes](../../moe/configs/d1024-240tpp/velres.json) after [the Delta and Loop mHC continuations](2026-12-25-delta-and-loop-mhc-continuations.md). The new run uses the [signed Dense design](2026-12-25-velres-signed.md) and follows the [MoE Chord initialization convention](2026-12-05-moe-chord-optimizer-alignment.md).

## Architecture and training

The [plugin](../../moe/methods/velres/) wraps each native attention and expert sublayer within its original FSDP block. Start the velocity at zero. Keep the signed, bounded h-only lookahead, full-displacement write, directional step bounds and four-band G16 retention. Both the branch and prediction reads defer the normalization of the combined state to the original learned MoE RMSNorm, followed by GatedNorm. The last gate uses the updated position and the last MLP's incoming velocity.

Draw the backbone first in native order. Initialize the 22 control matrices with a zero-mean normal of standard deviation 0.006. MuonH keeps each matrix's initial norm fixed. Zero read biases and 0.01 scales give near-zero initial read coefficients. Use the native MuonH group for the matrices and Adam for one-dimensional controls. Peak rates are 0.00506381653 and 0.00116857305 respectively. The model has 4,707,869,162 total and 347,890,154 active parameters. The [cost proof](../../moe/evidence/costs/d1024-240tpp/velres.json) gives +0.1537% relative to the reference without changing expert width.

Use the d1024-240tpp schedule with seed 42, 11 layers, width 1,024, 256 experts with top-4 routing, 512-wide routed experts and a 1,024-wide shared expert. Keep eight H100s, BF16 FSDP2, FP32 reductions, 4,096-token rows, eight rows per device and two accumulation rounds per update. Train from scratch for 64,973 updates or 34,064,564,224 tokens. Use GPU-resident training state, the original tiled linear loss, and the pinned uv lock.

## Evaluation and checks

The MoE trainer includes upstream changes checked against Interactive-Active-AI/NextTransformer at `8c6772b`. The model, optimizer, training stream, tokenizer, budget and schedule agree with the previous Chord experiment. The updated protocol samples evenly spaced validation rows and adds the pinned SciQ file to the resources. Use the [current score definitions](../../moe/evaluation/score.py). Evaluate scheduled six-task MoE-CORE at steps 16,162, 32,325, 48,487 and 64,973. The final score uses eleven tasks and reports four additional probes. The earlier Chord run's original composite used different tasks and weights.

Before queuing, validate 32,768-token fused and split site gradients and a short-sequence, full-width 11-block FSDP update on eight ranks. Check both evaluation paths with capped examples on a two-block model. These measurements check execution only. At the queue handoff, run a separate full-configuration two-update smoke with capped intermediate and final CORE, optimizer checks and a checkpoint round trip. Require the smoke to pass before starting a fresh formal run with ID `5b4b5517`. Retain each scheduled CORE checkpoint and the two latest rolling checkpoints.
