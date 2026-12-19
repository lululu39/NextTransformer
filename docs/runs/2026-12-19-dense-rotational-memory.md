# Rotational Memory in Dense

The [residual plugin](../../nexttransformer/methods/rotational_memory/__init__.py) leaves the position update additive. Every token carries its own D-dimensional memory, initialized from the same learned vector. At each attention or FFN site the branch reads a memory-conditioned input.

    q = RMSNorm(h + lambda * m)
    u = Branch(q)
    h_next = h + u
    m_next = exp((eta / D) * (u h^T - h u^T)) m

The matrix exponential is orthogonal in exact arithmetic. It rotates the component of m in the plane of h and u and leaves the orthogonal complement unchanged. If h and u are collinear the update is the identity. The order of plane rotations can matter even when the final positions coincide.

The [kernel](../../nexttransformer/methods/rotational_memory/kernels.py) removes the component of u parallel to h for the rotation only. The rest of the computation uses scalar products and the sine and cosine coefficients of a rank-two exponential. With mean inner products, the learned turn parameter eta absorbs the width scaling shown above. The kernel fuses both state updates and the next normalized read. Backward recomputes the geometry from BF16 inputs with FP32 reductions. The last FFN writes only h since its memory would have no consumer.

## Configuration

[Rotational Memory](../../configs/residual/rotational_memory.json) inherits Standard Residual's 23 layers, width 1,536, FFN width 6,144, full attention, value embeddings, smear, pre-norm and zero output projections. The shared initial vector starts at unit RMS from a normal draw after backbone initialization. The 46 read gains start at zero and the 45 turn parameters start at one. All 1,627 extra parameters use auxiliary AdamW with peak LR 0.000848528137423857 and zero weight decay. At initialization the zero read gains and branch outputs delay gradients to the turn parameters and initial memory.

The [fixed-shape check](../../evidence/costs/rotational-memory/rotational_memory.json) counted 1,355,812,195 parameters and 4,678,459,432 training FLOPs per token, 0.1297% above the common SSSL anchor. The registered source fingerprint passed.

## Eight-H100 verification

- The [tests](../../tests/test_rotational_memory.py) compare the rotation and derivatives to a full FP64 matrix exponential, including zero and collinear cases. They also test update order, noncontiguous inputs and a three-block recurrence with nonzero feedback.
- Across eight ranks at D = 1,536, the lowest vector gradient cosine against the FP64 reference with matching BF16 state boundaries was 0.9999986. Worst relative vector gradient error was 0.164%. The largest observed relative change in memory norm after 45 synthetic BF16 rotations was 0.179%.
- The 169 shared tensors and initial logits matched Standard Residual bitwise. The variable-length scorer completed all 22 CORE tasks with up to 32 examples per task and a 2,048-token cap. A subsequent FSDP forward and backward on 256 synthetic tokens per rank produced finite gradients for all 169 trainable tensors.
- One fused transition and next read on 8 × 2,048 × 1,536 activations took 107 µs forward and 336 µs forward plus backward. The unfused Torch reference took 4,566 µs and 13,815 µs respectively. These are medians of eight rank medians over 31 CUDA Graph replays on shared GPUs. They measure only the transition, excluding the branch computations.
