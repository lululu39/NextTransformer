# VelRes Adaptive Retention at 8,000 updates

Insert [Adaptive Retention](../../configs/residual/velres_adaptive_retention.json)
between the [β = 1 and β = 0 controls](2026-12-27-velres-fixed-beta.md).
Use the first 8,000 steps of [signed VelRes](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/bc249029)
as the dynamic four-band reference. The MoE plan follows all three Dense runs.

Each of the first 45 sublayers has 16 independent retention rows. They read
the full h and each control 96 channels. The weights and biases of these
rows start at zero. The existing modulation scales start at 0.01.

```text
β_g = 2 sigmoid(z_g)
v_next,g = β_g v_g + η U_g
```

At initialization β is 1 and its derivative with respect to z is 0.5.
The first sublayer has v₀ = 0, so its retention gradient is zero. Subsequent
sublayers can attenuate or amplify prior velocity. The learning comparison
with β = 1 starts with identical effective retention. The comparison with
signed VelRes changes both the range and the initialization of β.

The read kernel stores sigmoid(z) for group zero and the logits for the other
15 groups. The write kernel scales the decoded retention and the gradients
of those gates by two. It uses the scaled retention in the velocity gradient.
The write rate η keeps its original sigmoid and 0.5 initialization. The
signed read, directional gains and final position update and readout are unchanged.

## Checks and budget

- [Numerical tests](../../tests/test_velres_adaptive_retention.py) verified
  the identity write and its slope across all 16 groups on eight H100s.
  At 257 and 16,384 rows per rank, the fused and split outputs and gradients
  matched bitwise. Relative L2 error versus the FP64 write reference was at
  most 0.001660 and cosine similarity was at least 0.9999986.
- The full model matched the signed initialization outside the retention
  biases. Initial logits and optimizer groups matched. The 22-task CORE
  smoke check and subsequent sharded backward passed.
- [Cost proof](../../evidence/costs/velres-adaptive-retention-20261227/velres_adaptive_retention.json)
  gives 1,357,200,154 parameters and +0.31459% FLOPs relative to the anchor.
- Train from scratch, seed 42, BF16, FA3, 23 layers, width 1,536, FFN 6,144,
  12 value tables, native Muon and AdamW, eight ranks, eight sequences per
  rank, eight accumulation rounds, 2,048 context. Use the same ClimbMix
  order and 46,875-step schedule. A separate three-update smoke run precedes
  training. Measure BPB every 250 steps on 41,943,040 tokens, keep the 2K
  checkpoint, and run full CORE-22 at step 8,000 before saving the resumable
  endpoint. The budget is 8,388,608,000 training tokens.
