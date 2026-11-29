# NeMo mHC speed and same-checkpoint gradients

The two optional mHC paths use the NextTransformer BF16 router projection and zero initialization, its gate definitions, its 20 rounds of column-first log-Sinkhorn and its sum readout. The router function is compiled for both. AutoModel supplies its compiled stream collapse and expand. Megatron Core supplies the Triton stream read and write kernels, the Triton write backward and its native Torch aggregate backward. Both run in the existing training environment. [Source provenance and launch commands](https://github.com/lululu39/NextTransformer/blob/3794f5b736aebc88dc0ff2ef53070817f4c1e030/nexttransformer/runtime/residual_kernels/README.md)

## Eight-H100 real-data timing

Each mHC backend ran 50 fresh seed-42 updates with attention VE enabled. The timings use the median and interquartile range of steps 11–50. Geometry, model parameter digest, all optimizer groups, LR multipliers and the final packed data buffers on all eight ranks match the native run. The 23-layer model used width 1,536, FFN 6,016, context 2,048, 8 rows per microbatch per GPU, accumulation 8, 1,048,576 tokens per update, FA3 and BF16. The validation BPB at 50 covers 1,048,576 tokens. The native trainer used DDP with sharded optimizer state. The prior speed note has been corrected to distinguish that path from the separate FSDP preflight. [Original matched controls](2026-11-29-residual-kernel-parity.md)

| mHC backend | Median seconds/step | IQR, seconds | Time / Standard | Tokens/s | Peak GiB | Step 50 train CE | Step 50 BPB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native Torch | 5.6136 | 5.603–5.623 | 3.004× | 186,792 | 66.24 | 5.79564 | 1.75520 |
| Previous Triton | 2.9049 | 2.901–2.916 | 1.555× | 360,964 | 64.65 | 5.81378 | 1.75375 |
| NeMo AutoModel | 2.5545 | 2.550–2.563 | 1.367× | 410,481 | 64.28 | 5.72539 | 1.73396 |
| Megatron Core | 2.6719 | 2.667–2.680 | 1.430× | 392,442 | 64.30 | 5.78447 | 1.75176 |

AutoModel ran 2.20× as fast as native Torch and 1.14× as fast as the previous Triton backend over this window. The replicated Standard Residual control ran at 1.8685 seconds per update. The separately measured nanochat mHC steady step time was 1.385× its vanilla baseline.

## Identical weights and packed tokens

For each model, load the checkpoint from step 50 of the native Torch run. All paths receive the same 16,384 validation targets (one 2,048-token row on each of eight ranks). Compute the ordinary next-token CE and one backward pass through the whole model. The gradient comparison covers every trainable tensor after native DDP gradient averaging. The mHC routing group contains projections, gates and biases across all 46 sites. The Block AttnRes routing parameter contains all 47 depth queries. A second native run estimates backward repeatability on this machine.

Relative L2 is the norm of the difference divided by the Torch reference norm. Each metric weights coordinates by their magnitude. Logit statistics cover the whole vocabulary at every position. Each independently trained checkpoint in the speed table can follow a slightly different trajectory.

| Model | Backend | Logit relative L2 | Δ mean CE | Top-1 changes | All-gradient relative L2 | All-gradient cosine | Routing-gradient relative L2 | Routing-gradient cosine |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mHC | Native Torch repeat | 0.000% | +0.0000000 | 0 | 0.094% | 0.99999956 | 0.063% | 0.99999994 |
| mHC | Previous Triton | 0.153% | -0.0000446 | 24 | 0.188% | 0.99999823 | 0.087% | 0.99999984 |
| mHC | NeMo AutoModel | 0.220% | -0.0000896 | 36 | 0.330% | 0.99999470 | 0.274% | 0.99999653 |
| mHC | Megatron Core | 0.274% | -0.0000901 | 63 | 0.365% | 0.99999342 | 0.232% | 0.99999951 |
| Block AttnRes | Native Torch repeat | 0.000% | +0.0000000 | 0 | 0.064% | 0.99999980 | 0.030% | 0.99999995 |
| Block AttnRes | NeMo Triton | 0.191% | -0.0000280 | 43 | 0.368% | 0.99999329 | 0.340% | 0.99999431 |

Separate eight-rank sharded forward/backward checks exercised the full-width no-VE mHC model with both new stream implementations. The measured training times above are all VE-on.

The JSON also records individual mHC projection, bias and gate gradient groups, gradient norms, input/target hashes per rank and software digests. [Measurements](artifacts/nemo-mhc-gradient-comparison-20261129.json)

To reproduce every row, use the [comparison revision](https://github.com/lululu39/NextTransformer/tree/3794f5b736aebc88dc0ff2ef53070817f4c1e030) and the two native Torch model checkpoints. The current audit compares the two retained backends against Torch and a Torch repeat.

```bash
torchrun --standalone --nproc-per-node=8 -m launch.check_residual_gradients \
  --site-config /path/to/site.local.json \
  --mhc-checkpoint /path/to/mhc/checkpoint_00000050/model.pt \
  --attnres-checkpoint /path/to/attnres/checkpoint_00000050/model.pt \
  --output /path/to/gradient-comparison.json
```

## Fork decision

The fork adopted NeMo AutoModel for mHC and NeMo Triton for Block AttnRes on November 29, 2026. Both VE settings use these implementations for research training. At matched seed, initialization, data and learning rates, AutoModel mHC ran at 2.555 s/step (previous stream kernels 2.905, Megatron Core 2.672). The selected Block AttnRes ran at 2.139 s/step (native Torch 2.785). The full-gradient relative L2 differences from native Torch on the paired 16,384-token batch were 0.330% for AutoModel and 0.368% for Block AttnRes.

The previous custom mHC stream kernels, the Megatron Core operators and their dedicated comparison launcher were retired from the active tree. The [previous mHC stream implementation](https://github.com/lululu39/NextTransformer/blob/3794f5b736aebc88dc0ff2ef53070817f4c1e030/nexttransformer/runtime/residual_kernels/mhc.py), [Megatron Core implementation](https://github.com/lululu39/NextTransformer/tree/3794f5b736aebc88dc0ff2ef53070817f4c1e030/nexttransformer/runtime/megatron_mhc) and [historical launcher](https://github.com/lululu39/NextTransformer/blob/3794f5b736aebc88dc0ff2ef53070817f4c1e030/launch/train_nemo_mhc.py) are preserved at this revision. Use it for exact continuation of runs using a retired backend. The active mHC still uses the TE log-Sinkhorn kernel. [Current fork launcher](../../nexttransformer/runtime/residual_kernels/README.md)

After cleanup, the fork launcher selected the expected backend for all four registered configurations on eight H100s. Each full-width, full-depth model passed an FSDP forward and backward on 128 synthetic tokens per rank with nonzero residual branches and finite gradients for all trainable parameters. The retained compute source files match their timed revisions byte for byte.
