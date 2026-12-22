# Flat-Aligned · Read-aligned memory correction

[Configuration](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_aligned.json) · [Reference](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_aligned/__init__.py) · [Triton](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_aligned/kernels.py) · [Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_flat_aligned.py)

## Local update

The model retains [Flat's](../../nexttransformer/methods/chordres_flat/README.md) zero initial memory, normalized lookahead, Soft Force, parallel and perpendicular position steps and additive position update. Each token uses the actual branch input q as its projection axis. Given the displacement U, define

    P(x) = x - q dot(q, x) / dot(q, q)
    b = beta m
    L(z) = ½ ||z - b||² + ρ/2 ||P(z - U)||²
    m_next = b + eta P(U - b)     where eta = ρ / (1 + ρ)

For zero q the projector is the identity. Since P is an orthogonal projector, the update exactly minimizes the local quadratic in real arithmetic. It leaves the component of b parallel to q unchanged and shrinks the perpendicular error by 1 - eta. The local objective treats the current observations as fixed. The outer language modeling loss differentiates through U and q, including the projector axis. This is a design inspired by the read/write alignment in [OperLoop](https://arxiv.org/pdf/2609.37379#page=5). It applies to one extra D-dimensional vector per token after each attention and FFN.

Five h-conditioned scalar controls are used at each nonterminal sublayer. Both beta and eta have zero initial logits and start at 0.5. The fifth row holds the eta logit until the fused write. Both write controls share Flat's memory modulation scale initialized to 0.01. The final FFN uses Flat's original three-control read and position-only write. The [audit](../../evidence/costs/chord-flat-aligned/chordres_flat_aligned.json) counted 1,356,161,141 parameters and 4,682,851,833 training FLOPs per token, 0.2237% above the Dense SSSL anchor.

## Eight-H100 verification

- The FP64 reference matched an independent solve of the local normal equations. The normalized branch input and position update matched Flat bitwise for matched inputs and position controls. The fused write's maximum relative error was below 0.17% and minimum cosine exceeded 0.999998 across the sampled width-1,536 forward and gradient comparisons.
- The shared weights, initial logits and optimizer ownership matched the control. A capped CORE-22 check used at most 32 examples per task and context 2,048. A subsequent FSDP forward and backward on 256 synthetic tokens per rank produced finite gradients for all 395 trainable tensors.
- For 8 × 2,048 × 1,536 activations, Flat-Aligned took 171 µs forward and 663 µs forward plus backward per residual read/write, compared with 160 µs and 585 µs for Flat. Two warps per write row gave the best paired time among one, two and four. These are medians over eight rank medians from 31 interleaved CUDA Graph replays on shared H100s. They exclude the attention, FFN and optimizer. Reconstructing q inside the write introduced rounding differences, so the kernel reuses the BF16 tensor that the branch consumed.

## Queued comparison

At 13:42 Beijing time on 20 December 2026 the controller was armed behind [Flat-Complement](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/7fa2ab7c). The queued revision is [907f1b7](https://github.com/lululu39/NextTransformer/tree/907f1b76710d9f69f0add0c4dc5a811c02060084) with the same uv.lock, ClimbMix manifest and tokenizer as [Flat](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e3cd477b). A separate three-step real-data smoke check precedes the fresh W&B run `dense-Flat-Aligned-2k-seed42` under `yibozhong657-none/nexttransformer-chordres`.

Seed 42, BF16, eight H100s and eight microbatches per GPU of eight 2,048-token sequences give 1,048,576 tokens per update. Native Muon and AdamW retain the 40-step warmup and 46,875-step schedule. The 350,573 auxiliary parameters use AdamW with peak LR 0.000848528137423857. Validate BPB every 250 updates and save a resumable checkpoint at the 2,000-update stop (2,097,152,000 input tokens). The first full CORE milestone falls outside this segment.
