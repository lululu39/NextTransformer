# NeMo residual kernels on this fork

The fork uses NeMo AutoModel for four-stream mHC and NeMo Triton for eight-group Block AttnRes in CUDA BF16 research training. The local and Slurm launchers select the backend from the registered model configuration. Both the native VE-on controls and their attention-VE-off ablations use the selected backend.

| Config | Research backend |
|---|---|
| `mhc.json`, `mhc_official_no_ve.json` | NeMo AutoModel compiled stream collapse and expand |
| `attnres.json`, `attnres_no_ve.json` | NeMo Triton depth attention |
| [Fixed recursive mHC](../../../configs/looped/mhc_fixed_recursive.json) | NeMo AutoModel compiled stream collapse and expand |
| [Fixed recursive Block AttnRes](../../../configs/looped/attnres_fixed_recursive.json) | NeMo Triton depth attention |

```sh
launch/train.sh --config configs/residual/mhc.json --output /path/to/run \
  --site-config /path/to/site.json --micro-batch 8 --eval-batch 8 --core-max-tokens 2048
```

With torchrun directly, use `-m launch.train_residual_kernels`. For an original Torch control or continuation of a native Torch checkpoint, use `-m nexttransformer.train`. Formal runs use the official reference path. Periodic research evaluations use the training model. For standalone kernel comparisons, initialize or load the native model and call `nexttransformer.runtime.residual_kernels.attach(model)` on CUDA BF16.

## Implementation

- mHC keeps Next's seeded BF16 router projection, gate definitions, sum readout and 20 rounds of column-first log-Sinkhorn. The compiled collapse and expand come from [NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel/blob/cb998c99824d4a832574a23541b86ce7e36bd856/nemo_automodel/components/models/deepseek_v4/layers.py). The shared log-Sinkhorn retains the [NVIDIA Transformer Engine kernels](https://github.com/NVIDIA/TransformerEngine/blob/v2.20.2/transformer_engine/common/triton/mhc.py).
- Block AttnRes retains Next's per-sublayer queries, history groups, parameter-free key RMS normalization and final read. Its forward and backward use the [NeMo kernels ported through nanochat](https://github.com/yibozhong/nanochat/blob/ce3963cdcb7c998216a1606181107a016de82881/nanochat/attnres_triton.py).
- Each backend records its own code fingerprint. The retained mHC backend keeps its earlier AutoModel signature. Earlier accelerated AttnRes checkpoints can resume with the identical retained operators. The cleanup maps the original combined signature only for that exact pair of files.

The [comparison and selection record](../../../docs/runs/2026-11-29-nemo-mhc-gradient-parity.md) includes timings, paired logits and gradients for every candidate, and the revision for reproducing the retired implementations. The vendored NVIDIA files retain their notices and [Apache 2.0 license](LICENSE-Apache-2.0).
