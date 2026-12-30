# Simple VelRes with position and velocity conditioned gates

[Preset](../../configs/residual/velres_simple_g16_alpha_hv.json) ·
[Model](../../nexttransformer/methods/velres_simple_g16_alpha_hv/) ·
[Shared kernels](../../nexttransformer/methods/velres_simple_g16/kernels.py) ·
[Tests](../../tests/test_velres_simple_g16.py)

The preceding [orthogonal run](2026-12-30-velres-alpha-orthogonal-training.md)
stopped by request at logged step 5,740. Its 2K, 4.5K, 5K and 5.5K
checkpoints were removed, with the logs and metrics preserved.

## Method

This variant starts from [Simple VelRes + alpha](2026-12-28-velres-simple-g16-alpha.md).
At each attention and FFN site the three G16 gate families and scalar step
read both states. The final readout has its own pair of 16-row projections.
Each term uses all 1,536 channels. The two projections share one modulation
scale per family and one bias per output row.

```text
x = h / sqrt(mean(h²) + 1e-6)
m = v / sqrt(mean(v²) + 0.05²)
z_g = s_g (W_h,g x + W_v,g m) + b_g
μ = 2 tanh(z_μ / 2)
β = sigmoid(z_β)
η = sigmoid(z_η)
α = 2 sigmoid(z_α)
q = unit(unit(h) + μ ⊙ m)
u = α F(q)
h' = h + u
v' = β ⊙ v + η ⊙ u
```

The signed read retains the parent's unit normalization and small-norm
clamp. The last FFN updates both streams. The head then uses only the
signed read formula with the final states. No rotation is applied.
The original projection weights, biases and scales keep their initialization.
All 47 W_v matrices start at zero and share the auxiliary AdamW group with
W_h (peak LR 0.000848528137423857, zero weight decay).

## Implementation and checks

Each projection reads the state at its BF16 write boundary. The kernel
applies the inverse RMS to the small projected vector, shares the
statistics with the signed read and accumulates both contributions in
FP32 before scaling. Backward includes both normalization derivatives
and both terms of the shared scale gradient. With fixed v0 = 0, the
first W_v always has zero gradient. The reference projects one shared
zero row there. CUDA elides the zero product and returns a zero gradient.
The remaining 45 sublayer matrices and final readout matrix are active.
All 47 matrices remain in the model and optimizer.

Compared with the parent, the new projections add 3,486,720 parameters
for a total of 1,362,786,463. The [cost audit](../../evidence/costs/velres-alpha-hv-20261231/velres_simple_g16_alpha_hv.json)
passed at +0.994488% over Dense with FFN 6144 and depth 23. The shared
code change also refreshes three existing source fingerprints and
cost proof paths. Their model, protocol and FLOP counts are unchanged.

- Across eight H100 GPUs, 257 and 16,384 rows and both the internal
  and final boundaries, setting W_v to zero gave bitwise equality
  for h, v, q, gates and all shared gradients. Full-model logits
  matched the parent with randomized nonzero branch outputs and W_h.
- With nonzero W_v, the minimum cosine for gradients versus an independent
  FP64 expression with BF16 state rounding was 0.9999965. The largest
  relative L2 error for the new weight gradients was 0.000026.
- Gate logging, the fused loss with ignored targets, capped CORE-22
  evaluation and the subsequent eight-rank FSDP backward passed.
  All 354 trainable parameter tensors had finite gradients.
- The native DDP synthetic full-batch check used nine optimizer updates.
  Taking the median of the six slowest-rank times after three warmups
  gave 1.877 s/update, 558,622 tokens/s, 33.32% theoretical MFU and
  39.25 GiB peak allocation per GPU. Synthetic weights were discarded.

## Training

[Run 75c46314](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/75c46314)
started from scratch on December 31, 2026 at 01:00 Beijing time.
The [frozen source and lockfile](https://github.com/lululu39/NextTransformer/tree/4d772bce52d02e79b26640039dc5b7baa556f65d)
match the checks. The training path keeps the squared-ReLU replay FFN
and `--speedups readout`. The formal recipe uses seed 42, BF16, FA3,
eight H100s, ClimbMix, eight 2,048-token sequences per GPU and eight
accumulation rounds. It preserves the 46,875-step Muon/AdamW schedule
for 49.152B tokens. Validation logs gate distributions every 250 steps.
Full CORE-22 evaluations are scheduled at 8K, 16K, 24K, 32K, 40K and
46,875. Checkpoints use the same 500-step rolling interval, two rolling
copies, the 2K comparison snapshot and native 5K interval.

Initial BPB (3.168741714124218), first-update loss (10.397693648934364)
and gradient norm (0.4079785943031311) matched the h-only gate baseline.
At step 10, every rank had the same 46 nonzero W_v matrices, including
the terminal readout. Only the first attention matrix remained zero.
The first 10-step log recorded 552,601 tokens/s, 32.96% MFU and 39.25
GiB peak allocated memory per GPU.
