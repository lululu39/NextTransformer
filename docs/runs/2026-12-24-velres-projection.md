# VelRes velocity projection and readout

Pause the [four-band VelRes run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a1023078) after the full step 24,000 CORE-22 and native checkpoint. Keep its original source for resume. Run [VelRes A](../../configs/residual/velres_a.json) and [VelRes A+B](../../configs/residual/velres_ab.json) in order from scratch, each through the first 2,000 optimizer steps of the 46,875-step schedule.

## A · Project the entire candidate velocity

Keep the normalized lookahead, raw force F, directional step U and 16 full-channel retention gates from [VelRes](../../nexttransformer/methods/memres_g16_momentum/README.md). For each of the 45 velocity writes, use the existing projection on h to predict one additional logit per token. Its weight row and bias start at zero, with the existing write modulation scale initialized to 0.01. The resulting sigmoid strength starts at 0.5.

```text
x = h + U
c = beta * v + eta * U
v_next = c - lambda * x * dot(x, c) / dot(x, x)
h_next = x
```

Use zero radial correction at zero position. Compute x and c in FP32 before rounding the stored states. This filters both retained velocity and the new displacement. There is no Delta erasure.

## A+B · Read the velocity at the output

Keep A unchanged. The last MLP updates only the position. Use its incoming velocity in a scalar readout, with one learned gamma initialized to zero.

```text
logits_input = RMSNorm(h_final + gamma * v_in)
```

This is the existing final RMSNorm. The terminal site performs only the addition. The trainable gamma and the extra projection rows use the existing auxiliary AdamW group.

## Protocol

Use the training stack from `cca21b4` with the shared fused VelRes backward. The trainer, optimizer, data loader and dependency lock match the original four-band run. Keep seed 42, 23 layers, width 1,536, FFN width 6,144, all 12 attention value tables, 2,048-token packed ClimbMix rows, BF16 and FA3. Each update uses 8 devices, 8 rows per device and 8 accumulation steps. The two segments each process 2,097,152,000 input tokens. The 40-step warmup and full decay schedule are unchanged. Use periodic validation BPB through 2,000 and keep a complete resumable checkpoint. The first scheduled CORE event is at 8,000.

| Run | Parameters | Training FLOPs vs. anchor |
|---|---:|---:|
| dense-velres-A-2k-seed42 | 1,357,267,781 | +0.3280% |
| dense-velres-AB-2k-seed42 | 1,357,267,782 | +0.3282% |

The [projection checks](../../tests/test_velres_projection.py) cover an independent FP64 derivative, the full candidate velocity, the terminal addition, and the split and fused backward paths. The eight-rank preflight compared seeded weights and initial logits to the parent, exercised all 22 CORE tasks with at most 32 examples each, then checked FSDP backward with nonzero branch outputs. Each training segment is preceded by a separate untracked three-step smoke run.
