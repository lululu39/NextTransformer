# Flat-Complement-Delta

[Configuration](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_complement_delta.json) · [Reference](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement_delta/__init__.py) · [Triton](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement_delta/kernels.py) · [Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_flat_complement_delta.py)

## What gets written

Each token carries its position h and one D-dimensional memory m through the network. The five controls, branch read, position step U and terminal FFN match [Flat-Aligned](2026-12-20-flat-aligned.md). The new rule corrects the retained memory along a single direction, given by the component of U orthogonal to the new position.

    x = h + U
    u = U − proj_x(U)
    b = βm
    k = u / ‖u‖
    v = ‖u‖
    m_next = b + η (v − dot(k, b)) k

The correction minimizes ½ ‖z − b‖² + ρ/2 (dot(k, z) − v)² for η = ρ/(1 + ρ). The prediction error along k shrinks by a factor of 1 − η. Other components of b are preserved. When the prediction is already correct, the correction vanishes. β and η are token-dependent sigmoids initialized to 0.5. The local objective defines the update and adds no training loss.

The fused write evaluates η (1 − dot(u, b) / dot(u, u)) u and recomputes u in backward. Gradients include the dependence of u on U and x. At x = 0 the projection is zero. When ‖u‖ ≤ 10⁻⁶ ‖U‖ the kernel keeps b, so FP32 roundoff from a collinear step cannot create a spurious unit key. This also covers the initial zero-output branches.

## Checks on eight H100s

- The reference matched a direct solve of the local problem. Tests covered perfect predictions, excessive and conflicting predictions, extreme gates, collinear updates and zero forces. The fused position matched Flat bitwise on paired inputs. At width 1,536, the largest relative L2 error against the FP64 normalized-key oracle was 0.001671 and the smallest cosine exceeded 0.9999986 across the sampled forward and backward tensors.
- All 398 initial parameter tensors and initial logits matched Aligned. The variable-length CORE check ran all 22 tasks with up to 32 examples per task and context 2,048. A subsequent synthetic FSDP pass at 256 tokens per rank produced finite gradients for all 395 trainable tensors.
- At 8 × 2,048 × 1,536, residual read and write took 155.3 µs forward and 600.5 µs including backward. Aligned took 171.6 µs and 664.0 µs. These are medians over eight rank medians of 31 interleaved CUDA Graph replays on shared H100s, excluding attention, FFN and optimizer. Two warps per write row gave the lowest paired time among one, two and four.
- The [cost audit](../../evidence/costs/chord-flat-complement-delta/chordres_flat_complement_delta.json) counts 1,356,161,141 parameters and 4,683,612,558 training FLOPs per token, 0.2400% above the Dense anchor.

## Queued 2K run

Queued at 15:04 Beijing time on 20 December 2026 after [Flat-Complement-Increment](2026-12-20-flat-complement-increment.md). A three-step real-data smoke check precedes the fresh run `dense-Flat-Complement-Delta-2k-seed42` at [4d91e81](https://github.com/lululu39/NextTransformer/tree/4d91e8129cc363583d6fb530cb1e13712aa5a6b2). The training protocol, ClimbMix order, tokenizer and uv.lock match [Aligned](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/072b63d4).

Seed 42, BF16, eight H100s and eight microbatches of eight sequences per GPU at context 2,048 give 1,048,576 tokens per update. Keep the 40-step warmup, 46,875-step schedule and native Muon and AdamW groups. The 350,573 residual parameters use auxiliary AdamW at peak LR 0.000848528137423857. Validate BPB every 250 updates and stop at step 2,000 with a resumable checkpoint after 2,097,152,000 tokens. Full CORE falls outside this segment.
