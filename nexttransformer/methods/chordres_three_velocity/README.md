# Chord with three tangent velocities

Each token starts at the native unit-RMS position and three zero velocities. The sublayer projects normalized position into a shared lookahead, two shared softplus position steps, three softmax routing logits, and independent retention and parallel/perpendicular velocity gains for each stream. Retentions start at 0.2, 0.5 and 0.9. All six write gains start at 0.5 and evolve independently of retention. Position-step biases, native auxiliary optimizer, learned modulation scales, soft force, tangent projection and zero branch initialization follow the six-control default. Routing uses the read modulation scale. Terminal MLP omits unused velocity outputs.

The branch reads the normalized lookahead along the weighted sum of velocities. The position update uses the weighted average of the three individual force projections, with the usual squared-norm floor at zero. Each velocity projects to the new tangent plane and splits the same realized displacement against its own projected direction. Attention and MLP each run once.

CPU reference operators expose the forward and backward to the protocol cost ledger. BF16 CUDA uses fused Triton read and write VJPs, normalized gate projection with split parameter reductions, and compiled control nonlinearities. Velocity storage is contiguous across three full-width streams per token.

During inference, the per-token control transform flattens batch and sequence into a variable row count. The control width stays fixed at six or fifteen. This uses the original coefficient formula and avoids tracing a graph per CORE prompt shape. Gradient-enabled training retains its fixed-shape compiled function.
