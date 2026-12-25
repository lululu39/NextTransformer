# VelRes with soft velocity normalization

[This full Dense run](../../configs/residual/velres_soft_v.json) changes one term in the [unified two-source read](2026-12-25-velres.md). At every attention, MLP and terminal read, normalize the velocity using the [Chord soft denominator](../../nexttransformer/methods/chordres_update_soft_force/) with τ = 0.05. Apply it only when reading velocity. The accumulated velocity and directional decomposition use the original v.

```text
H = h / sqrt(max(mean(h²), 1e-12))
V = v / sqrt(mean(v²) + 0.05²)
Read(h, v) = RMSNorm((1 − α) H + α V)
```

The velocity normalization has derivative I / τ at zero. Its operator norm is bounded by 20. This bound applies to the velocity normalization alone. Each of the 47 gates starts at α = 0.5. The terminal gate reads the updated position and mixes it with the last MLP's incoming velocity.

The three-step check for the previous formula measured global gradient norms of 0.408, 283.37 and 473.58. Its [formal run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/62efd73a) logged every ten steps after the first and was stopped at update 250 before the first rolling checkpoint. Use the same three batches to check the new startup gradients before training from scratch.

Preserve the prior model's 1,357,200,154 parameters, zero velocity initialization, G16 retention bands, seed 42, BF16, FA3, ClimbMix order, tokenizer, eight ranks, 2,048-token context, 1,048,576 tokens per update, Muon and AdamW groups and 40-step warmup. Run 46,875 steps with the existing validation, checkpoint and full CORE-22 schedule over 49.152B tokens. The [cost audit](../../evidence/costs/velres-soft-v-20261225/velres_soft_v.json) gives +0.3207% relative to the anchor. [Tests](../../tests/test_velres.py) cover the zero-velocity derivative, small velocities, the original control and both fused and split gradients.
