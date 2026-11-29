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
