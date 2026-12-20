# Separating the write origin from the velocity update

The next three Dense runs follow [C and Chord-flat](2026-12-18-dense-position-and-flat.md). The paired runs share ClimbMix order, seed 42, native zero branch initialization, 23 layers, width 1536, FFN 6144, VE, smear and the native optimizer. Keep the 46,875-update schedule with 40 warmup steps. Eight H100s train in BF16 at context 2,048, microbatch eight and accumulation eight. Each fresh run stops after validation and a full checkpoint at 2,000 updates (2,097,152,000 tokens). Compare periodic validation BPB at equal update counts. The first CORE event is later than this screen.

## Two by two

Every cell uses q = N(h + mu v) to evaluate the branch, soft force with tau 0.05, and the original two token-dependent step sizes to construct U. The write origin is either h or q. In both cases the realized displacement is measured from h. Given h_next = N(origin + U), let u and d be the projections of v and h_next − h into the tangent plane at h_next.

| Origin | Latest displacement only | Learned velocity memory |
| --- | --- | --- |
| h | [Step memory](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/configs/residual/chordres_step_memory.json) | [Original Chord](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5) 0.811408 |
| q | [Anchor step memory](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/configs/residual/chordres_anchor_step_memory.json) | [Historical anchor](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/6c82dd35) 0.813242 |

The first two new runs set v_next = d. They omit the unneeded retention and gain parameters. The historical controls learn v_next = beta u + gamma_parallel d_parallel + gamma_perp d_perp with the split along u. Rows compare the whole memory update, including its extra parameters. Columns compare where the residual correction starts. Both rows retain the lookahead read. The two historical runs are reused at update 2,000.

## Third run, velocity first

[Velocity-first Chord](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/configs/residual/chordres_velocity_first.json) uses [B](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e98f14c0) as the paired control. It keeps zero initial velocity, four h-conditioned controls, no directional splits, and the spherical state. First compute the soft force f at q.

    w = beta * v + gamma * f
    h_next = N(h + alpha * w)
    v_next = tangent(w, h_next)

This borrows the order of a momentum update. TMMFormer additionally normalizes velocity before moving, has independent velocity embeddings and unconstrained positions. Here the initial alpha = 0.05 and gamma = 0.5 are inherited from B. Consequently the initial force coefficient before position normalization is 0.025 versus 0.05 in B. Beta and gamma are active even in the terminal MLP since the new velocity now drives the final position. The comparison changes both the memory input and its role in the position update.

## Verification

| Candidate | Total parameters | Training cost deviation |
| --- | ---: | ---: |
| Step memory | 1,356,022,766 | +0.201% |
| Anchor step memory | 1,356,022,766 | +0.201% |
| Velocity first | 1,356,093,514 | +0.209% |

The fixed-shape cost audit and method fingerprints passed. Eight-rank [forward and derivative checks](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/tests/test_chord_step_memory.py) covered all three fused writes, rest and nonzero movement, the normalized anchor gradient, and the final velocity coefficients. A separate eight-rank FSDP forward/backward used 256 synthetic tokens per rank and yielded finite gradients for all trainable tensors. Each real-data smoke test must pass before its corresponding fresh training run starts.
