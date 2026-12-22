# Flat with complementary memory

[Configuration](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/configs/residual/chordres_flat_complement.json) · [Reference](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement/__init__.py) · [Fused write](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement/kernels.py) · [Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_flat_complement.py)

## Experiment

Start from [six-control Flat](../../nexttransformer/methods/chordres_flat/README.md). Keep its initial zero memory, normalized lookahead, Soft Force, position update and directional memory write. Use the incoming memory m for both splits. After computing the ordinary Flat candidate, subtract a learned fraction of its component parallel to the updated position.

    h_next = h + U
    candidate = beta m + gamma_parallel U_parallel + gamma_perp U_perp
    lambda = sigmoid(bias + memory_scale * W_lambda RMSNorm(h))
    m_next = candidate - lambda * h_next * dot(h_next, candidate) / dot(h_next, h_next)

The gate reads h at each token and each sublayer. A zero-initialized projection row and bias give lambda = 0.5 at initialization. The extra row shares Flat's memory modulation scale, which starts at 0.01. The terminal FFN keeps the original three-control Flat read and position-only write. This adds 45 × 1,537 = 69,165 parameters. The two persistent D-dimensional states have the same size as Flat.

The projection uses FP32 h_next and candidate before either is rounded to BF16. At h_next = 0 the correction is zero. A gate value of zero recovers Flat and one removes the full parallel component. With finite learned logits this is a soft constraint. The main position remains unconstrained. The experiment tests whether reducing overlap with h helps. Directional similarity alone does not establish redundant information.

## Verification

The [cost audit](../../evidence/costs/chord-flat-complement/chordres_flat_complement.json) counts 1,356,299,471 parameters and 4,684,369,297 training FLOPs per token, 0.2562% above the common anchor and 0.037% above Flat. All registered method fingerprints passed.

The eight-H100 checks matched Flat's shared initial parameters, initial logits, branch reads and position writes with paired inputs. Tests included both limiting gate values, the halfway case, orthogonal and parallel memory, a zero position, zero forces and gradients through the gate. The minimum cosine against the FP64 oracle exceeded 0.999998. After a variable-length CORE-22 smoke check capped at 32 examples per task, all 485 trainable tensors received finite gradients in an eight-rank FSDP check on synthetic inputs.

Median CUDA Graph timings per residual sublayer on 8 × 2,048 × 1,536 BF16 tensors were 167.0 µs forward and 634.6 µs forward plus backward. Flat measured 162.5 and 588.7 µs. These are medians of eight rank medians from 31 interleaved replays with two warps per write row. The read computes the seventh logit in the existing projection and the write fuses the sigmoid and memory correction. The timings exclude attention, FFN and optimizer work.

## Dense 2K launch

[Flat-Complement](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/7fa2ab7c) started at 13:08 Beijing time on 20 December 2026 from [revision f51d5d1](https://github.com/lululu39/NextTransformer/tree/f51d5d16042194ae2ac9cd213f5005b2803590b6) with the pinned uv.lock. It follows [Flat-PA](2026-12-20-flat-pa.md) and uses the original Flat six-control update as the comparison. The separate three-step smoke check matched 443 shared parameter tensors or slices and the initial logits. All 45 added projection rows and biases changed by the third update. The last two smoke updates averaged 509K tokens/s on eight H100s. Peak allocated memory reached 49.05 GiB.

The training run starts fresh from seed 42 and keeps Flat's ClimbMix order, attention value embeddings, smear, zero branch output initialization and native optimizer groups. Each of eight H100s accumulates eight BF16 microbatches of eight sequences of length 2,048. All 488,903 residual parameters use auxiliary AdamW with peak LR 0.000848528137423857. The schedule retains 40 warmup steps and the full 46,875-step horizon. This segment validates BPB every 250 updates and stops after the 2,000-step validation and full resumable checkpoint. Compare against Flat at 0.810270 and Flat-PA at 0.810349. Full CORE is first due at 8,000 updates.
