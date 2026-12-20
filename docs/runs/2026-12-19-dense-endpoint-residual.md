# EndpointRes · Self-conditioned endpoint prediction in Dense

[Endpoint Residual](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/nexttransformer/methods/endpoint_residual/__init__.py) takes one step per full Transformer block. The first attention reads the current state. Each later attention also sees the previous estimate of the final hidden state. The skip path always starts at the current state.

    n = L - i                          # i = 0, ..., L - 1
    q = h                              # i = 0
    q = h + feedback[i-1] * (m - h)     # i > 0
    y = h + Attention_i(RMSNorm(q))
    p = y + FFN_i(RMSNorm(y))
    h_next = h + (p - h) / n
    m_next = p

At n = 1 the readout receives p directly. The network has only the causal language modeling loss. The term “endpoint” describes the interpolation rule. Training supplies no intermediate target for p. In exact arithmetic, m - h equals n times the previous displacement, and the update scales the sum of the two branch outputs by 1/n. A control with feedback fixed to zero would isolate the contribution of self-conditioning under this same step schedule.

## Implementation and budget

The [Triton kernel](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/nexttransformer/methods/endpoint_residual/kernels.py) forms p, advances h, and computes the next attention input in one pass. It preserves BF16 boundaries for p, h_next and q, with FP32 interpolation and reductions. Inference carries h_next and the normalized read. Training keeps h_next and p for backward, reconstructs the read, and reduces one feedback gradient per block. Gradients propagate through both paths.

The [configuration](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/configs/residual/endpoint_residual.json) matches [Standard Residual](../../configs/residual/residual_standard.json) except for the method. It uses 23 layers, width 1,536, FFN 6,144, full attention with value embeddings, smear, and the native zero output projections. All 22 scalar feedback weights start at zero in the auxiliary AdamW group, with peak LR 0.000848528137423857 and zero weight decay. The registered protocol uses seed 42, sequence length 2,048 and 1,048,576 tokens per update.

The [fixed-shape cost check](../../evidence/costs/endpoint-residual/endpoint_residual.json) counted 1,355,810,590 parameters and 4,674,838,333 training FLOPs per token, 0.0522% above the Dense SSSL anchor and 0.0116% above Standard Residual. The source fingerprint passed.

## Bounded verification on eight H100s

The checks used the repository lockfile with PyTorch 2.9.1+cu128 and Triton 3.5.1. These checks preceded the 8K launch below.

- [GPU tests](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/tests/test_endpoint_residual.py) exercised noncontiguous inputs, positive, negative and zero feedback, and a four-block explicit memory reference with nonzero projections. The first FFN and all feedback weights received gradients.
- Across eight ranks and remaining depths 2, 9 and 23, the lowest cosine similarity of a vector gradient against an FP64 oracle with the same BF16 state boundaries was 0.999996. Worst relative vector gradient error was 0.276%.
- All 169 shared parameter tensors and initial logits on a 128-token input matched Standard Residual bitwise. A capped CORE-22 check used up to 32 examples per task and variable lengths up to 2,048. An eight-way FSDP forward and backward on a synthetic 256-token sequence per rank then produced finite gradients for all 167 trainable tensors.
- For a single transition on 8 × 2,048 × 1,536 activations, the median fused forward took 105 µs and forward plus backward took 212 µs. These are medians across ranks of 31 CUDA Graph replays per rank while another training job shared the GPUs. They cover only the transition and next RMSNorm. The timings exclude the attention and FFN computations.

## EndpointRes 8K launch

[Dense EndpointRes](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/7e1503d8) started from seed 42 on 19 December 2026 at 17:30 Beijing time. The user stopped the [Arc continuation](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/ff951455) early. Its last logged update was 4,410. The model and all eight rank files in its step 4,000 checkpoint passed SHA-256 verification.

The run uses [revision 85977ea](https://github.com/lululu39/NextTransformer/tree/85977ea76cd4b5bbea128f87e334cf524438d31f) and its pinned uv.lock. The training and evaluation settings, tokenizer, and ClimbMix manifest match Arc. Only the residual method changed in the model configuration. Each of eight H100s processes eight microbatches of eight 2,048-token sequences per update in BF16. The three-step real-data smoke check ran separately with tracking disabled. Its loss moved from 10.397694 to 10.244358, and it saved all nine checkpoint files. The tracked run began again at step zero.

The segment uses the original 46,875-step schedule with 40 warmup steps. It validates every 250 updates and keeps two rolling checkpoints at a 500-step interval. It stops after 8,000 updates (8,388,608,000 tokens), the scheduled full CORE-22 evaluation at context 2,048 and a resumable checkpoint.

The owner ended this run early on 19 December 2026 at 18:17 Beijing time to start [Rotational Memory](2026-12-19-dense-rotational-memory.md). The last logged training update was 1,400. The last validation measured 0.846418 BPB at step 1,250. There was no full CORE result. The EndpointRes checkpoints were discarded at the owner's request.
