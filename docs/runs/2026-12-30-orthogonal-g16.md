# Orthogonal mixing and four gate scales

[Model and kernels](../../nexttransformer/methods/single_stream_g16_orthogonal/) ·
[Tests](../../tests/test_single_stream_g16_orthogonal.py) ·
[Measurements](artifacts/g16-orthogonal-20261230.json)

This is a benchmark-only implementation based on the original
[BF16 G16 read/write model](2026-12-29-g16-boundary.md).
No pretraining run, persistent optimizer updates or W&B run were started.
The three presets share one method ID, with the group count in the model
options. G16 is the requested default. G8 and G4 are timing controls.

## Equations and precision

For each of the 46 sublayers, let G be the number of groups and D = 1536.
All gate logits use the complete normalized state of the current token.

```text
x = RMSNorm(h)
β = sigmoid(sβ Wβ x + bβ)
η = 2 sigmoid(sη Wη x + bη)
μ = 2 sigmoid(sμ Wμ x + bμ)
α = 2 sigmoid(sα Wα x + bα)
q = μ ⊙ x
U = F(q)
S = A − Aᵀ
ΔQ = solve(I − S, 2S)
V = β ⊙ reshape(h, G, D/G)
H_next = V + ΔQ @ V + η ⊙ reshape(α U, G, D/G)
```

The matrix identity Q = I + ΔQ follows by adding (I − S) to 2S.
Only the retained state is mixed. The groups do not share scales across
gate families or sublayers. Each of the four learned scalars starts at
0.01. The projection is a zero-initialized (3G+1) × D matrix. Biases
initialize β, η, μ and α to 0.99, 1, 1 and 0.05. The separate attention
and FFN matrices A start at zero. One parameter of shape (46, G, G)
holds all independent matrices in the residual AdamW group.

- CUDA computes ΔQ with a single batched FP32 solve. The cache is keyed
  by parameter identity, device, storage address and version. All eight
  accumulation rounds share the solve. After an optimizer update a new
  version invalidates it. The backward reuses the saved ΔQ and evaluates
  dS = (I+Q)ᵀ dQ (I+Q)ᵀ / 2, then dA = dS − dSᵀ.
- The reference cost graph executes the equivalent pivot-free elimination
  on the small systems. The symmetric part of every leading block of
  I − S is identity. All pivots are nonzero in real arithmetic.
- The fused Triton write retains V and the branch addition in FP32.
  The correction matmul uses BF16 tensor-core inputs with FP32
  accumulation, then the new hidden state is stored as BF16. Small G
  uses repeated diagonal blocks of ΔQ for independent 96-channel strips.
  This does not mix channels across strip positions. Both paths in the
  backward contribute to dV. The adjoint of the correction uses the same
  tensor-core convention.
- The normalized activation is reconstructed from h and the inverse RMS
  inside backward tiles. The Q matrix has no token axis. No extra
  normalization, mixing gain, velocity, Sinkhorn or CPU offload is used.

## Timing

Seed 42, eight H100 80GB GPUs, native DDP, FA3, BF16, fixed synthetic
inputs, 23 layers, FFN 6144, eight rows of 2048 tokens per GPU and eight
accumulation rounds. Each measured step includes forward, backward, DDP
synchronization and native Muon/AdamW. Evaluation, data loading and
checkpoint I/O are excluded. Synthetic updates are discarded.

| Preset | Params | FLOPs vs. SSSL | Tokens/s | MFU | Peak GiB/GPU |
|---|---:|---:|---:|---:|---:|
| [Original G16](../../configs/residual/single_stream_g16_dual_step_read.json) | 1,359,275,012 | +0.512% | 560,904 | 33.29% | 40.56 |
| [Orthogonal G16](../../configs/residual/single_stream_g16_orthogonal.json) | 1,359,286,926 | +0.660% | 544,622 | 32.37% | 42.81 |
| [Orthogonal G8](../../configs/residual/single_stream_g8_orthogonal.json) | 1,357,581,246 | +0.369% | 549,899 | 32.59% | 42.64 |
| [Orthogonal G4](../../configs/residual/single_stream_g4_orthogonal.json) | 1,356,730,614 | +0.224% | 553,570 | 32.76% | 42.55 |

Both passes used ten steps per variant with the first three excluded.
Order was G4, G8, G16 and then G16, G8, G4, original G16. The original
control was measured once. Throughput is 1,048,576 divided by the
median of per-update median rank durations. Peak allocated GiB refers
to the maximum across measured steps and ranks. MFU uses the calibrated
per-token training FLOPs and 989 TFLOP/s per H100. Every variant passed
Dense calibration and control-flow preflight.

## Accuracy and monitoring

Initialization matched the parent logits bitwise on the eight-rank
validation check. Random nonzero A, scales, biases and gate projections
were compared with an independent FP64 direct-Q reference at 257 and
16,384 tokens on each GPU. The oracle evaluates at the BF16 projection
weights and pre-norm input of the actual forward. The lowest gradient
cosine was 0.9999957. Each launch was checked for BF16 tensor-core MMA
instructions in the compiled forward. For every synthetic optimizer step,
the full batch of 46 matrices was solved once, across all eight microbatches.

The following relative L2 errors compare BF16 Tensor Core products to
the FP64 direct solve and mix. Each row uses the median across eight
ranks, Gaussian A with the specified standard deviation, β = 0.99,
η = 1 and α = 0.05. The first pair compares the mixed history before
the update. The second pair includes the write and final BF16 rounding.

| G | std(A) | Q @ V | V + ΔQ @ V | Direct output | Correction output |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.0 | 0.00197 | 0 | 0.00257 | 0.00166 |
| 16 | 0.001 | 0.00197 | 2.91e-05 | 0.00258 | 0.00166 |
| 16 | 0.01 | 0.00223 | 0.000285 | 0.00278 | 0.00169 |
| 16 | 0.1 | 0.00256 | 0.00225 | 0.00305 | 0.0028 |
| 16 | 0.3 | 0.00256 | 0.00377 | 0.00305 | 0.00412 |
| 8 | 0.0 | 0.00197 | 0 | 0.00257 | 0.00166 |
| 8 | 0.001 | 0.00197 | 1.93e-05 | 0.00257 | 0.00166 |
| 8 | 0.01 | 0.00238 | 0.000179 | 0.0029 | 0.00167 |
| 8 | 0.1 | 0.0025 | 0.00171 | 0.003 | 0.00239 |
| 8 | 0.3 | 0.00258 | 0.00332 | 0.00307 | 0.00371 |
| 4 | 0.0 | 0.00197 | 0 | 0.00257 | 0.00166 |
| 4 | 0.001 | 0.00197 | 1.03e-05 | 0.00257 | 0.00166 |
| 4 | 0.01 | 0.00217 | 0.000103 | 0.00273 | 0.00167 |
| 4 | 0.1 | 0.00246 | 0.00104 | 0.00296 | 0.00197 |
| 4 | 0.3 | 0.00247 | 0.00229 | 0.00297 | 0.00283 |

The maximum absolute entry in QᵀQ − I was below 7.6e−7 for the FP32
solve across all tested random matrices. At initialization ΔQ is exactly zero.

The correction is especially useful near identity. When A has larger
entries, ΔQ can also become large and the correction can lose its
advantage. The orthogonality diagnostic applies to the solved matrix.
Rounding BF16 operands and the output introduces additional error.
These checks measure numerical behavior rather than downstream quality.

The [validation launcher](../../launch/train_single_stream_forgetting.py)
records gate histograms and a separate `rotation/step_XXXXXXXX.json`
with one record per attention and FFN sublayer. Each record contains
‖Q−I‖F, ‖Q−I‖F / √G and max |QᵀQ−I|. The same metrics use the
`rotation/<site>/` prefix when W&B is enabled. The normalized value is
suitable for comparing different G. The terminal normalization remains
the backbone's LM-head normalization.

Each variant passed an eight-rank CORE-22 smoke test capped at 32 examples
per task, followed by FSDP forward and backward with finite gradients.
All 46 matrices and 184 scales received nonzero gradients on the
nontrivial test input. The scorer exercised 463 distinct input shapes. No quality comparisons were made.
