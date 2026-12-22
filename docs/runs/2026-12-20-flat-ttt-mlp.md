# Flat-TTT-MLP

[Configuration](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_ttt_mlp.json) · [Reference](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_ttt_mlp/__init__.py) · [CUDA](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_ttt_mlp/kernels.py) · [Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_flat_ttt_mlp.py)

## Token-local prediction

The token carries h and 1,536 fast weights through depth. Its second vector is packed as 12 groups of two 8 × 8 matrices A and B. Both start at zero, belong to this token alone and have no optimizer state. Each group takes 16 rows of eight channels from the normalized position. The matrices persist through attention and FFN sublayers within this forward pass.

    X = reshape(RMSNorm(h))
    T = X + XA
    S = SiLU(T)
    P = SB

Flatten P to replace the incoming velocity in both the Flat lookahead and the split of Soft Force. Form the resulting displacement U and update h by addition. The local model predicts this displacement. The layer learns a retention β and step size η for each token, alongside the three Flat read and position controls. Both sigmoid gates start at 0.5.

    L(A,B) = ‖P − U‖²_F / (2 × 128)
    E = P − U
    A_next = βA − (η/128) Xᵀ [(E Bᵀ) ⊙ SiLU′(T)]
    B_next = βB − (η/128) Sᵀ E

The loss averages over the 128 scalar outputs of each group. This scales the inner step independently of the accumulated squared error across 16 examples and eight channels. The first nonzero target can update B even when A and B start at zero. The last FFN reads the predictor and only updates h. The local objective holds U fixed for the inner derivative. The outer language modeling gradient passes through both U and P and the explicit fast update. There is no extra outer loss.

## Verification on eight H100s

The implementation uses one CUDA block per token and one warp per 16 × 8 tile. BF16 matrix products accumulate in FP32. The backward kernel recomputes the MLP features and includes the SiLU second derivative. Only the two original state vectors persist across depth. Training retains the BF16 prediction for the backward pass.

- A separate FP64 oracle computes the inner step by differentiating the group loss and preserves its graph for the outer derivative. At width 1,536 the maximum relative L2 error was 0.00335 and minimum cosine was 0.9999944 across the sampled outputs and gradients. Additional checks isolated the memory path with β set to zero and verified both zero initialization and 46 consecutive synthetic writes.
- Initial weights and logits matched [Flat-Aligned](2026-12-20-flat-aligned.md). A variable-length CORE check covered all 22 tasks with at most 32 examples per task and a 2,048-token context. The following eight-rank synthetic FSDP forward and backward produced finite gradients for all 395 trainable tensors.
- Interleaved CUDA Graph measurements used 31 replays per rank on shared GPUs. At shape 4 × 2,048 × 1,536 the residual forward and backward together took 622 µs versus 332 µs for [Delta](2026-12-20-flat-complement-delta.md), using medians over eight rank medians. At the training shape of 8 × 2,048 × 1,536 the forward medians were 295 and 153 µs. Paired times at this larger shape were bimodal under concurrent use, with medians of 3,683 and 600 µs and 10th percentiles of 1,168 and 599 µs. These measurements exclude attention, FFN and the optimizer. End-to-end timing is pending.
- The [cost audit](../../evidence/costs/chord-flat-ttt-mlp/chordres_flat_ttt_mlp.json) reports 4,706,316,092 training FLOPs per token, 0.7259% above Dense. The count of 1,356,161,141 parameters matches Aligned.

## Queued comparison

At 17:02 Beijing time on 20 December 2026 the controller was armed after [Delta](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/3faa35a7). The training revision is [0d8493e](https://github.com/lululu39/NextTransformer/tree/0d8493e7a45c049e2d2ff1d884f6954aed154359). A separate three-step real-data smoke check must pass before the fresh W&B run `dense-Flat-TTT-MLP-2k-seed42` starts.

The tokenizer, ClimbMix manifest, dependency lock and training protocol match [Aligned](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/072b63d4). Seed 42, BF16, eight H100s, eight accumulation steps and eight sequences per rank at context 2,048 give 1,048,576 tokens per update. Keep the 40-step warmup, 46,875-step schedule, native Muon and AdamW and the auxiliary peak LR of 0.000848528137423857. Validate BPB every 250 steps and save a resumable checkpoint at 2,000 updates (2,097,152,000 input tokens). Full CORE falls outside the segment.
