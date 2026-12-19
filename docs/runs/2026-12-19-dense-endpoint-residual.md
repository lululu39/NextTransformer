# Self-conditioned endpoint prediction in Dense

[Endpoint Residual](../../nexttransformer/methods/endpoint_residual/__init__.py) takes one step per full Transformer block. The first attention reads the current state. Each later attention also sees the previous estimate of the final hidden state. The skip path always starts at the current state.

    n = L - i                          # i = 0, ..., L - 1
    q = h                              # i = 0
    q = h + feedback[i-1] * (m - h)     # i > 0
    y = h + Attention_i(RMSNorm(q))
    p = y + FFN_i(RMSNorm(y))
    h_next = h + (p - h) / n
    m_next = p

At n = 1 the readout receives p directly. The network has only the causal language modeling loss. The term “endpoint” describes the interpolation rule. Training supplies no intermediate target for p. In exact arithmetic, m - h equals n times the previous displacement, and the update scales the sum of the two branch outputs by 1/n. A control with feedback fixed to zero would isolate the contribution of self-conditioning under this same step schedule.

## Implementation and budget

The [Triton kernel](../../nexttransformer/methods/endpoint_residual/kernels.py) forms p, advances h, and computes the next attention input in one pass. It preserves BF16 boundaries for p, h_next and q, with FP32 interpolation and reductions. Inference carries h_next and the normalized read. Training keeps h_next and p for backward, reconstructs the read, and reduces one feedback gradient per block. Gradients propagate through both paths.

The [configuration](../../configs/residual/endpoint_residual.json) matches [Standard Residual](../../configs/residual/residual_standard.json) except for the method. It uses 23 layers, width 1,536, FFN 6,144, full attention with value embeddings, smear, and the native zero output projections. All 22 scalar feedback weights start at zero in the auxiliary AdamW group, with peak LR 0.000848528137423857 and zero weight decay. The registered protocol uses seed 42, sequence length 2,048 and 1,048,576 tokens per update.

The [fixed-shape cost check](../../evidence/costs/endpoint-residual/endpoint_residual.json) counted 1,355,810,590 parameters and 4,674,838,333 training FLOPs per token, 0.0522% above the Dense SSSL anchor and 0.0116% above Standard Residual. The source fingerprint passed.

## Bounded verification on eight H100s

The checks used the repository lockfile with PyTorch 2.9.1+cu128 and Triton 3.5.1. No training run or checkpoint was created.

- [GPU tests](../../tests/test_endpoint_residual.py) exercised noncontiguous inputs, positive, negative and zero feedback, and a four-block explicit memory reference with nonzero projections. The first FFN and all feedback weights received gradients.
- Across eight ranks and remaining depths 2, 9 and 23, the lowest cosine similarity of a vector gradient against an FP64 oracle with the same BF16 state boundaries was 0.999996. Worst relative vector gradient error was 0.276%.
- All 169 shared parameter tensors and initial logits on a 128-token input matched Standard Residual bitwise. A capped CORE-22 check used up to 32 examples per task and variable lengths up to 2,048. An eight-way FSDP forward and backward on a synthetic 256-token sequence per rank then produced finite gradients for all 167 trainable tensors.
- For a single transition on 8 × 2,048 × 1,536 activations, the median fused forward took 105 µs and forward plus backward took 212 µs. These are medians across ranks of 31 CUDA Graph replays per rank while another training job shared the GPUs. They cover only the transition and next RMSNorm. End-to-end training throughput was not measured.
