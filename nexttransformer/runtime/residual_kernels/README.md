# mHC and Block AttnRes execution backend

This optional CUDA BF16 path runs the NextTransformer residual equations with the same public configurations, parameter names, checkpoint tensors, initialization and optimizer groups. The method ID continues to select the original model. The launcher records the execution backend and its source digest in the software identity for resume checks. The original Torch trainer remains available. Research mode is required because equivalent reductions can round differently in BF16.

```sh
torchrun --standalone --nproc-per-node=8 -m launch.train_residual_kernels \
  --config configs/residual/mhc.json --output /path/to/run \
  --site-config /path/to/site.json --micro-batch 8 --eval-batch 8 --core-max-tokens 2048
```

Use `configs/residual/attnres.json` for the original eight-group Block AttnRes. The paired attention-VE-off configurations are `configs/residual/mhc_official_no_ve.json` and `configs/residual/attnres_no_ve.json`. Input smear and residual wiring follow their respective VE-on parents. Named no-VE models remove only the attention tables and gates. For standalone scoring, call `attach(model)` after loading the checkpoint on a BF16 CUDA training shell.

## Kernel provenance and native semantics

- Four-stream mHC uses the log-space Sinkhorn kernels from [NVIDIA TransformerEngine v2.20.2](https://github.com/NVIDIA/TransformerEngine/blob/v2.20.2/transformer_engine/common/triton/mhc.py), selected by [nanochat's NVIDIA backend](https://github.com/yibozhong/nanochat/blob/ce3963cdcb7c998216a1606181107a016de82881/nanochat/nvidia_connections.py). Transposition at the boundary preserves NextTransformer's column-then-row order for its 20 iterations. Keep the original BF16 normalized router GEMM, bias ordering, sigmoid gates and final sum readout. The aggregate and expand/combine operations are adapted to the existing stream-major layout with explicit forward and backward Triton kernels. The expand/combine path rounds the mixed residual and output product before their BF16 addition.
- Block AttnRes uses the [NeMo kernels vendored in nanochat](https://github.com/yibozhong/nanochat/blob/ce3963cdcb7c998216a1606181107a016de82881/nanochat/attnres_triton.py). The learned query is the original per-sublayer vector. Keys retain parameter-free RMS normalization with the native epsilon. Store the embedding and completed partials once per group and use the native group's start indices and last-layer query. The forward uses the native BF16 score/mixture boundaries; reductions and some backward intermediate precision differ from the unfused PyTorch implementation.
- The vendored NVIDIA files retain their copyright notices. Their Apache 2.0 license is included in this directory. Both backends use the existing Torch/Triton environment.

## NeMo mHC comparison

Use `-m launch.train_nemo_mhc --mhc-kernel automodel` with the same arguments and config as the example above to select the NeMo AutoModel compiled collapse/expand. Select `--mhc-kernel megatron` for Megatron Core's Triton stream kernels. Both paths use the same compiled Next router, BF16 gate boundaries and 20-iteration log-Sinkhorn. The original Next parameter layout, initializer and sum readout determine the model and checkpoint schema. The previous Triton launcher has a separate software identity.

AutoModel's collapse and fused expand are ported from [DeepseekV4HyperConnection](https://github.com/NVIDIA-NeMo/Automodel/blob/cb998c99824d4a832574a23541b86ce7e36bd856/nemo_automodel/components/models/deepseek_v4/layers.py). Only the three residual functions use `torch.compile`. Megatron's Triton aggregate, post-BDA and associated backward operators are sourced from [fused_mhc_kernels.py](https://github.com/NVIDIA/Megatron-LM/blob/3355ea7af1becccd7a100a0e8d6c231554515a03/megatron/core/fusions/fused_mhc_kernels.py). Its Triton policy uses the native Torch backward for stream aggregation and accumulates the residual write in FP32. See the [same-weight output and gradient comparison](../../../docs/runs/2026-11-29-nemo-mhc-gradient-parity.md).
