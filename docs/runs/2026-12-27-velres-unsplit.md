# VelRes with one token-dependent position gain

The [β = 1 continuation](2026-12-27-velres-fixed-beta.md) was stopped at
logged step 8,600. Its latest complete checkpoint is at 8,500. Both controls
below start from scratch and use the original signed VelRes schedule through
step 8,000. Run the fixed-retention arm first, followed by dynamic G16.
The previously queued β = 0 and MoE runs follow on their original revisions.

| Retention | Directional reference | Single gain | Single-gain parameters | FLOPs vs. anchor |
|---|---|---|---:|---:|
| β = 1 | [a284ef37](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a284ef37) | [Fixed](../../configs/residual/velres_beta1_unsplit.json) | 1,356,022,812 | +0.1273% |
| Four-band G16 | [bc249029](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/bc249029) | [Dynamic](../../configs/residual/velres_signed_unsplit.json) | 1,357,129,452 | +0.2755% |

Each of the 46 reads keeps the signed velocity path. At each site one full-width
projection of h and one bias predict α = 2 sigmoid(z), initialized at 0.05.
This removes 46 × 1,537 parameters and the velocity-direction projection.

```text
F      = Branch(Read(h, v))
U      = α(h) F
h_next = h + U
v_next = β ⊙ v + η(h) U
```

Keep the learned scalar η initialized at 0.5. Dynamic retention uses the
original four consecutive groups per initial rate (0.2, 0.4, 0.6, 0.8).
The last MLP writes only h and the terminal read uses that updated position
and the incoming velocity. The [shared implementation](../../nexttransformer/methods/memres_g16_momentum/)
uses two control rows before write gates in both new methods. The
directional methods keep three, with their original checkpoint layout.

Eight-H100 checks verified the common initialization and optimizer settings
against each directional parent and a capped CORE-22 pass followed by a
sharded backward pass. [Kernel tests](../../tests/test_velres_unsplit.py)
include 257 and 16,384 tokens per rank, comparison to an independent FP64
write and bitwise parity of the fused and separate forward and backward paths.

Use seed 42, zero initial velocity, BF16, FA3, 23 layers, width 1,536,
FFN 6,144, 12 value tables, native Muon and AdamW, and the same ClimbMix
order. Use eight ranks with eight 2,048-token sequences per rank and eight
accumulation rounds. Keep the full 46,875-update schedule, periodic BPB
every 250 steps, a retained 2K checkpoint and full CORE-22 at the 8K
resumable endpoint. Compare the two gain choices within each retention
setting and compare retention within each gain choice.
