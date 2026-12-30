# Simple VelRes with one projection of the normalized state sum

[Preset](../../configs/residual/velres_simple_g16_alpha_sum.json) ·
[Model](../../nexttransformer/methods/velres_simple_g16_alpha_sum/) ·
[Triton kernels](../../nexttransformer/methods/velres_simple_g16_alpha_sum/kernels.py) ·
[Tests](../../tests/test_velres_simple_g16.py)

The preceding [HV experiment](2026-12-31-velres-simple-g16-alpha-hv.md)
stopped by request at logged update 2,550. Its checkpoints at steps
2,000 and 2,500, including the pinned copy, were removed. Its training
logs and validation metrics remain available.

## Gate inputs

Each attention and FFN site projects a sum of two normalized vectors
with one 49-row matrix. The independent terminal read uses the same
input rule with a 16-row matrix. Each site has its own parameters.

```text
x = h / sqrt(mean(h²) + 1e-6)
m = v / sqrt(mean(v²) + 0.05²)
z_g = s_g W_g (x + m) + b_g
```

The sum enters the projection directly. The token-dependent signed μ
still controls the separate branch read. Retention β and write η have
16 groups each, and the scalar α sets the step shared by h and v. The
original initialization is μ = 0, β = η = 0.5 and α = 0.05. All
projection weights start at zero and all modulation scales at 0.01.
The position update, velocity update and final readout follow
[Simple VelRes + alpha](2026-12-28-velres-simple-g16-alpha.md).
There is no orthogonal mixing.

The forward kernel rounds the two updated states to BF16, retains their
inverse RMS statistics and forms the sum in projection tiles. The
backward reuses one projected input gradient for both normalization
derivatives and reconstructs the sum for the shared weight gradient.
The mathematical reference uses the same inputs. The numerical tests
also compare with two products sharing one weight tensor, which checks
the addition of both contributions to its gradient.

## Verification

The [cost audit](../../evidence/costs/velres-alpha-sum-20261231/velres_simple_g16_alpha_sum.json)
passed with 1,359,299,743 parameters and 0.564% more training FLOPs per
token than the Dense anchor. Existing presets only refresh the shared
code fingerprints and proof paths.

- The initial model logits matched the original position-conditioned
  control bitwise on all eight GPUs. Tests with nonzero weights covered
  both internal sites and the terminal read, at 257 and 16,384 rows.
  Maximum relative L2 error versus FP64 with BF16 state rounding was
  below 0.000050 forward and 0.00265 backward. Minimum cosine for the
  shared weight gradient exceeded 0.9999999996.
- All 22 capped CORE tasks completed. The subsequent eight-rank FSDP
  backward produced 307 finite parameter gradients. Gate logging and
  the fused loss passed the checks.
- Nine synthetic DDP updates used the full training batch. The median
  slowest-rank duration over the final six updates was 1.824 seconds,
  or 575,020 tokens/s and 34.15% theoretical MFU. Peak allocation was
  38.89 GiB per GPU. These measurements exclude evaluation and checkpoint
  I/O. All synthetic updates were discarded.

## Training

[Run 4dea6de6](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/4dea6de6)
started from scratch on December 31, 2026 at 02:36 Beijing time.
The [training source and dependency lock](https://github.com/lululu39/NextTransformer/tree/4ebee99e86bcb7fe80a04e68f2d371bef2ebc9bb)
are pinned. It uses the prior HV execution settings, including FA3,
BF16, squared-ReLU activation replay and `--speedups readout`.
The native optimizer, seed 42 and ClimbMix order are unchanged. The
23-layer network has width 1,536 and FFN width 6,144. Eight H100 GPUs
each process eight 2,048-token sequences per microbatch with eight
accumulation rounds. The 46,875-step schedule covers 49.152B tokens.
BPB and gate statistics are logged every 250 steps. Full CORE-22 is
scheduled at 8K, 16K, 24K, 32K, 40K and 46,875.

Initial validation BPB (3.168741714124218), first-update CE
(10.397693648934364) and gradient norm (0.4079785943031311) matched
the independent HV control. At update 10, all 47 projection matrices
had nonzero norm, including the final readout. All ranks agreed on the
norms. The first 10-step training log reported 572,518 tokens/s,
34.00% theoretical MFU and 38.89 GiB peak allocated memory per GPU.
