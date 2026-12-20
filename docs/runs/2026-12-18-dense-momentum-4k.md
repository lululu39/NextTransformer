# Dense momentum comparison at 4,000 updates

Run B first, followed by TMMFormer. Compare to the [single-head Chord reference](2026-11-25-default-chordres-49b.md) at the same update (periodic validation BPB 0.792200 at 4,000). These are local prefixes. Neither reaches the first CORE evaluation at 8,000.

| Method | Parameters | Cost vs. anchor | Initial velocity |
| --- | ---: | ---: | --- |
| [B](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/configs/residual/chordres_unsplit.json) | 1,356,090,439 | +0.314% | Zero |
| [TMMFormer](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/configs/residual/tmmformer.json) | 1,409,429,440 | +0.112% | Independent token and position tables |

## Residual updates

B isolates the two directional splits jointly. The original fused Chord path consumes the same learned step in both directions, and likewise the same learned write gain. The four controls depend only on the position. The terminal sublayer needs only lookahead and step. Soft force, the sphere and tangent projection are unchanged.

    q = ChordRead(h, v, mu)
    f = F(q) / sqrt(mean(F(q)^2) + 0.05^2)
    h_next = unit_RMS(h + alpha * f)
    v_next = tangent(beta * v + gamma * (h_next - h), h_next)

TMMFormer follows the authors' [two-substep implementation](https://github.com/gaijingchu/Momentum-Streams-for-Optimizer-Inspired-Transformers/blob/f2a896a08bc575653a215688e448f16e9c771651/formers/tmm/model.py) and [default embedding initialization mode](https://github.com/gaijingchu/Momentum-Streams-for-Optimizer-Inspired-Transformers/blob/f2a896a08bc575653a215688e448f16e9c771651/formers/tmm/train_owt.py). Each attention or MLP substep has independent bias-free LayerNorms and learned scalars. The sigmoid controls mu and beta start at 0.5. The softplus controls gamma and nu start at log(2) and 1. Initial velocity uses 53,477,376 parameters drawn at standard deviation 0.02.

    f = F(LayerNorm_read(h + mu * v))
    v_next = LayerNorm_velocity(beta * v + gamma * f)
    h_next = h + nu * v_next

This ports the residual mechanism to the shared NextTransformer shell. Both methods keep native rotary attention, VE, smear, zero-initialized attention and MLP output projections, and the native optimizer. The velocity tables use the token embedding group. Residual controls and LayerNorm gains use auxiliary AdamW with peak LR 0.000848528137423857. The authors' original training recipe on OpenWebText differs.

## Schedule and checks

Start each method from seed 42 on ClimbMix, with 23 layers, width 1536, FFN 6144, BF16, eight H100s, 2,048 context, eight rows per GPU and eight accumulation steps. Keep the native 40-step warmup and 46,875-step schedule. Stop at the segment boundary after 4,000 updates (4,194,304,000 tokens), including the 250-step validation cadence and a resumable eight-rank checkpoint. The pinned dependencies are in [uv.lock](../../uv.lock).

The fixed-shape ledger and method fingerprints passed. GPU checks covered outputs and vector-Jacobian products against the direct unsplit equations and the upstream TMM block with identical test branches. Both full models passed a separate eight-rank FSDP forward/backward on synthetic sequences. Production uses the native distributed trainer.

## Launch record

Both methods passed three full-batch updates on real ClimbMix data using the frozen training revision `9c0f64dfe566a4ef3d751d7afcab37ab9a322ffb`. All eight ranks verified identical initialization of 169 shared tensors relative to the reference Chord. Each smoke test produced a checkpoint with a model and eight rank files.

| Method | First CE | Third CE | Peak allocated GiB |
| --- | ---: | ---: | ---: |
| B | 10.39769 | 10.24083 | 49.04 |
| TMMFormer | 10.39817 | 9.86441 | 51.47 |

The [B run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e98f14c0) started from scratch with no admission findings. The queued successor is `dense-TMMFormer-4k-seed42` in the same project. Neither run inherits the smoke optimizer or data cursor.
