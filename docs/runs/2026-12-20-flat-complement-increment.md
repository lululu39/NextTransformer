# Flat-Complement-Increment

[Config](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_complement_increment.json) · [Method](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement_increment/__init__.py) · [Shared reference](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement/__init__.py) · [Triton](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement/kernels.py) · [Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_flat_complement.py)

## What the comparison tests

Does filtering the retained memory help when the new write is already filtered? In [Flat-Complement](2026-12-20-flat-complement.md), the projection acts on the whole candidate. This experiment changes only its argument. Both variants split the position update U along the incoming memory m.

    h′ = h + U
    b = βm
    w = γ∥ U∥ + γ⊥ U⊥
    P(x) = h′ dot(h′, x) / dot(h′, h′)       with P = 0 when h′ = 0
    Complement            m′ = b + w − λ P(b + w)
    Complement-Increment  m′ = b + w − λ P(w)

At fixed inputs and gates the difference is λ P(b). The seventh token-dependent gate λ starts at sigmoid(0) = 0.5. The final FFN writes only h′. Both variants carry one extra vector per token and have 1,356,299,471 parameters. The [cost audit](../../evidence/costs/chord-flat-complement-increment/chordres_flat_complement_increment.json) counts 4,684,781,440 training FLOPs per token, 0.2650% above Dense and 0.0088% above Complement.

## Eight-H100 checks

- At λ = 0 the fused write reproduces Flat bitwise in the test cases. With λ = 1 and a parallel write, the retained term and its direct gradient pass through unchanged. The original Complement kernel matched the archived forward and backward bitwise on paired inputs.
- At width 1,536 the maximum relative L2 error against the FP64 oracle across the sampled outputs and gradients was 0.00169 and the minimum cosine was 0.9999985. The two models matched in all initial parameters and logits.
- A capped CORE check passed on all 22 tasks with at most 32 examples per task and a 2,048-token context. An eight-rank FSDP pass on synthetic 256-token sequences then gave finite gradients for all 485 trainable tensors.
- Residual read and write together took 630.1 µs including backward, against 629.3 µs for Complement. These are medians over eight rank medians of 31 interleaved CUDA Graph replays on shared H100s at shape 8 × 2,048 × 1,536. The measurement excludes the branch and optimizer.

## Queued 2K comparison

Queued at 14:49 Beijing time on 20 December 2026 behind [Flat-Aligned](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/072b63d4). The controller requires a separate three-step real-data smoke check before starting the fresh run `dense-Flat-Complement-Increment-2k-seed42` at [a74c8a8](https://github.com/lululu39/NextTransformer/tree/a74c8a8e1492651c170a24d385cac247012d260c). The direct [Complement control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/7fa2ab7c) reached 0.809488 validation BPB at step 2,000.

The tokenizer, ClimbMix manifest, dependency lock, seed 42, BF16, 23 layers, width 1,536, FFN 6,144 and optimizer groups match the control. Eight H100s each accumulate eight microbatches of eight 2,048-token sequences. The 488,903 auxiliary parameters use AdamW with peak LR 0.000848528137423857. Keep the native 40-step warmup and 46,875-step schedule. Evaluate BPB every 250 steps and stop with a resumable checkpoint after 2,000 updates (2,097,152,000 tokens). The first full CORE evaluation falls outside this segment.
