# Residual kernels on this fork

The fork launcher selects one upstream [exact operator](../speedups/README.md)
for new CUDA runs. Other components keep their original execution paths.

| Dense or fixed-recursive model | Default speedup | Historical NeMo backend |
|---|---|---|
| `mhc`, `mhc_official_no_ve`, `mhc_fixed_recursive` | `hyper_connection` | AutoModel stream collapse and expand |
| `attnres`, `attnres_no_ve`, `attnres_fixed_recursive` | `depth_attention` | Triton depth attention |

```sh
launch/train.sh --config configs/residual/mhc.json --output /path/to/run \
  --site-config /path/to/site.json --micro-batch 8 --eval-batch 8 --core-max-tokens 2048
```

Use `-m launch.train_residual_kernels` with torchrun. Explicit `--speedups`
selections take precedence. For a native Torch control use `-m nexttransformer.train`
without speedups. The upstream trainer records the effective selection in
`state.software.speedups`.

Resume on the original pinned source. The launcher reads checkpoint metadata to
preserve the default exact operator, native Torch or a historical NeMo backend.
For a custom speedup selection, repeat the original flags. Native software and
checkpoint consistency checks still apply.

## Historical NeMo implementations

- mHC keeps Next's seeded BF16 router projection, gate definitions, sum readout and 20 rounds of column-first log-Sinkhorn. The compiled collapse and expand come from [NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel/blob/cb998c99824d4a832574a23541b86ce7e36bd856/nemo_automodel/components/models/deepseek_v4/layers.py). The shared log-Sinkhorn retains the [NVIDIA Transformer Engine kernels](https://github.com/NVIDIA/TransformerEngine/blob/v2.20.2/transformer_engine/common/triton/mhc.py).
- Block AttnRes retains Next's per-sublayer queries, history groups, parameter-free key RMS normalization and final read. Its forward and backward use the [NeMo kernels ported through nanochat](https://github.com/yibozhong/nanochat/blob/ce3963cdcb7c998216a1606181107a016de82881/nanochat/attnres_triton.py).
- Each backend records its own code fingerprint. The retained mHC backend keeps its earlier AutoModel signature. Earlier accelerated AttnRes checkpoints can resume with the identical retained operators. The cleanup maps the original combined signature only for that exact pair of files.

The [comparison and selection record](../../../docs/runs/2026-11-29-nemo-mhc-gradient-parity.md) includes timings, paired logits and gradients for every candidate, and the revision for reproducing the retired implementations. The vendored NVIDIA files retain their notices and [Apache 2.0 license](LICENSE-Apache-2.0).
