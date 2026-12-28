# Simple VelRes with G16 signed reads

[Model](../../nexttransformer/methods/velres_simple_g16/__init__.py) ·
[Triton kernels](../../nexttransformer/methods/velres_simple_g16/kernels.py) ·
[Dense configuration](../../configs/residual/velres_simple_g16.json) ·
[Cost proof](../../evidence/costs/velres-simple-g16-20261228/velres_simple_g16.json)

This experiment starts from the original [Signed VelRes](2026-12-25-velres-signed.md)
configuration (run `bc249029`, revision `c6de49e`). All 46 attention and FFN
sites use the same two-stream recurrence. Each token starts with the original
smear output as h and zero v.

```text
x           = h / sqrt(mean(h²) + 1e-6)
z           = scale * (W x) + bias
mu          = 2 tanh(z_mu / 2)
beta, eta   = sigmoid(z_beta), sigmoid(z_eta)
q           = unit(unit(h) + mu * v / sqrt(mean(v²) + 0.05²))
u           = F(q)
h_next      = h + u
v_next      = beta * v + eta * u
```

Every norm reduces across 1,536 channels. The original unit normalization
divides by sqrt(max(mean(x²), 1e-12)). One full-width projection produces
48 rows, with 16 consecutive rows for each family in the order above. Each
gate controls a contiguous 96-channel group. Weights and biases start at
zero, and each family's independent learned modulation scale starts at 0.01.
Initial gates are 0, 0.5 and 0.5. Both streams use the raw branch output.
After the last FFN, an independent 16-row projection reads the updated
states with the same signed formula. The normalized q directly enters the
existing LM head.

## Execution and validation

The first fused kernel writes h + u and projects the rounded position for
the next gates. The second writes velocity and computes the signed input.
The backward reduces the signed read derivative across the full width,
then combines the projection gradient with both residual paths. Paired
BF16 components approximate FP32 projections with tensor cores.

[Checks](../../tests/test_velres_simple_g16.py) on eight H100s covered the
input, intermediate boundaries and readout with 257 and 16,384 rows per
rank. Maximum relative L2 errors against FP64 with BF16 state boundaries
were 0.000072 for outputs and 0.00315 for gradients. Minimum gradient
cosine exceeded 0.999995. The model matched the 169 shared parameters
and initial logits of Signed VelRes. A 22-task capped CORE check was
followed by finite gradients on eight FSDP ranks. A synthetic DDP timing
check with the native optimizer measured 522k tokens/s, 31.0% MFU and
49.3 GiB peak allocated memory per GPU, excluding data loading and
evaluation. The median uses the last six of nine updates.

## Training

Run `dense-velres-simple-g16-46875-seed42` from scratch with the original
23 layers, FFN 6,144, seed 42, BF16, FA3, 2,048 context, ClimbMix order,
8 H100s, 8 sequences per microbatch and 8 accumulation rounds. Keep the
unchanged dependency lock, auxiliary AdamW group and 46,875-step schedule
(49.152B tokens). Total parameters are 1,359,228,995. Audited training cost
is 0.5505% above the Dense anchor.

Use the [gate logging entry point](../../launch/train_single_stream_forgetting.py).
During scheduled BPB evaluations it writes per-site and per-group moments
and histograms under `mu/`, `beta/` and `eta/`. The 47 signed sites include
the readout. The 46 pairs of write gates include the final FFN. Signed
histograms span [-2, 2] and sigmoid histograms span [0, 1]. W&B mirrors
the per-site means and distributions.
