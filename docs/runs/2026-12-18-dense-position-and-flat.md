# Dense Chord ablations at 2,000 updates

The [B and TMMFormer](2026-12-18-dense-momentum-4k.md) screen was shortened to 2,000 updates each, keeping the native 46,875-update schedule. [B](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e98f14c0) reached 0.812473 periodic validation BPB at that checkpoint. The next two independent runs follow [TMMFormer](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/9ef7c43e) in this order.

| Method | Paired control | Trainable dynamics | Total parameters | Cost deviation |
| --- | --- | --- | ---: | ---: |
| [C](../../configs/residual/chordres_position_only.json) | B | Token-dependent position step only | 1,355,881,316 | +0.102% |
| [Chord-flat](../../configs/residual/chordres_flat.json) | [Full Chord](2026-11-25-default-chordres-49b.md) | Six token-dependent controls, two directional splits | 1,356,230,306 | +0.219% |

## What each comparison identifies

C removes B's lookahead. Once the two pairs of directional gains are tied, velocity has no other path into the position. C therefore stores only h. With the same alpha controller, it is equivalent to B with mu fixed to zero.

    f = Soft(Branch(N(h)))
    h_next = N(h + alpha * f)

Chord-flat retains the full Chord controller, zero initial velocity, the normalized initial position, and the normalized lookahead read. It removes the spherical retraction of each position and the tangent projections in the velocity write together. Both decompositions use the incoming Euclidean velocity. The branch input uses the actual RMS of the sum since h and v need not be orthogonal.

    f = Soft(Branch(N(h + mu * v)))
    step = alpha_parallel * f_parallel + alpha_perp * f_perp
    h_next = h + step
    v_next = beta * v + gamma_parallel * step_parallel + gamma_perp * step_perp

Both use Soft(z) = z / sqrt(mean(z^2) + 0.05^2). A terminal sublayer omits the unconsumed velocity write. Fused BF16 kernels use FP32 reductions and recompute the update in backward.

The [existing anchor comparison](2026-12-01-chord-lookahead-anchor-2k.md) already measured the requested normalized write origin at the same budget. It reads q = N(h + mu * v), writes h_next = N(q + U), and records the displacement from h. Its 2,000-step BPB of 0.813242 versus 0.811408 for full Chord is historical. No new anchor training is scheduled.

## Protocol and verification

Use the identical ClimbMix manifest and tokenizer, seed 42, BF16, 23 layers of width 1536, FFN 6144, native VE, smear, zero branch output projections, native optimizer and 40 warmup steps. Eight H100s each use eight rows of 2,048 tokens and eight accumulation steps. Each fresh run stops after the validation and complete checkpoint at 2,097,152,000 input tokens. Evaluation runs every 250 updates. CORE starts at 8,000.

Fixed-shell calibration and the method fingerprints passed. [GPU tests](../../tests/test_chord_dense_ablations.py) compared outputs and vector-Jacobian products against explicit formulas, including zero force, nonzero controls, terminal writes, and the C vs. B read with zero lookahead. All eight ranks passed. A separate eight-way FSDP forward and backward on 256 synthetic tokens per rank gave finite gradients for 304 trainable tensors in C and 440 in Chord-flat. Each native job is gated on its own real-data smoke test after the predecessor releases the devices.

## Chord-flat continuation

At 2,000 updates, [C](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/b2b05a48) reached 0.815227 periodic validation BPB and [Chord-flat](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e3cd477b) reached 0.810270. We selected Chord-flat for the full 49.152B-token run after reviewing these interim results. The [flat control without velocity](2026-12-18-dense-flat-no-velocity-2k.md) keeps its 2,000-update budget. [Arc](2026-12-18-dense-arc-2k.md) is on hold.

The continuation uses the [original source and dependency lock](https://github.com/lululu39/NextTransformer/tree/e53436e50c035f33c214995bfa4c546e175f6c65) and the original output directory. The existing W&B run retains its display name, including `2k`. The original learning rate schedule covers all 46,875 updates, leaving 44,875 updates after the checkpoint. Keep the original CORE-22 evaluations at 8K, 16K, 24K, 32K, 40K and 46,875.

All eight ranks loaded the model, optimizer, RNG states and ClimbMix cursors from the verified 2,000-step checkpoint. Each data stream resumed at row 128,000. The first update completed at step 2,001 with a learning rate multiplier of 1.0. The W&B server recorded steps 2,010 and 2,020 under the original ID. The local metrics through 2,000 remain byte-for-byte unchanged.
