# GPU kernel parity for mHC and Block AttnRes

The local NextTransformer methods use an optional fused Triton forward and backward in the existing BF16 environment. mHC uses NVIDIA TransformerEngine 2.20.2 log-Sinkhorn and fused four-stream reads and writes. Block AttnRes uses the NeMo kernels from nanochat with the original eight groups and final read. The seeded models, optimizer and data pipeline come from the native NextTransformer builder. [Implementation and launch commands](https://github.com/lululu39/NextTransformer/blob/3a4ce6628f6896d02eafdb08ec62fec7e6969bcb/nexttransformer/runtime/residual_kernels/README.md)

## VE-on training comparison

Each backend trained from seed 42 for 50 updates on eight H100 80GB GPUs, processing 52,428,800 ClimbMix tokens per run. The 23-layer models used context 2,048, microbatch 8, accumulation 8, native FA3 and BF16, Torch 2.9.1+cu128 and Triton 3.5.1. The original 46,875-update LR schedule includes 40 warmup steps. The training timer below is the median of updates 11–50. Validation at steps 0 and 50 covered the same 1,048,576 tokens. Both implementations had identical model-parameter digests, parameter groups, LR multipliers and per-rank packed buffers and cursors.

| Method | Backend | Seconds/update | Tokens/s | Peak allocated GiB | LM CE at 50 | BPB at 50 |
|---|---|---:|---:|---:|---:|---:|
| mHC | Torch | 5.614 | 186,792 | 66.24 | 5.79564 | 1.75520 |
| mHC | Triton | 2.905 | 360,964 | 64.65 | 5.81378 | 1.75375 |
| Block AttnRes | Torch | 2.785 | 376,472 | 49.05 | 5.16041 | 1.55570 |
| Block AttnRes | Triton | 2.139 | 490,247 | 48.55 | 5.09997 | 1.54846 |

mHC ran 1.93× faster and Block AttnRes 1.30× faster. Across the 50 updates, the mean absolute paired training CE differences were 0.02588 and 0.03359. Independent BF16 training trajectories diverged slightly.

## Evaluation of the same weights

The Torch checkpoint at update 50 was evaluated twice on the same 131,072 held-out tokens. This measures the forward path separately from divergence between independently optimized checkpoints.

| Method | Torch CE | Triton CE | Triton minus Torch | Changed top-1 tokens |
|---|---:|---:|---:|---:|
| mHC | 5.85805285 | 5.85806862 | +0.00001577 | 0.099% |
| Block AttnRes | 5.24635575 | 5.24635913 | +0.00000338 | 0.215% |

The eight-rank sharded forward/backward checks also passed on the full-width VE-on and VE-off models with deliberately nonzero branches. Independent kernel checks exercised input and router gradients, stress-tested Sinkhorn logits and compared empty, partial and full AttnRes histories. The original model and the kernel backend have the same trainable parameter objects. The VE-off configurations have a GPU correctness check. The throughput numbers above were measured with VE on.

[Machine-readable measurements](artifacts/residual-kernel-parity-20261129.json)

## Time relative to each framework’s baseline

NextTransformer Standard Residual was remeasured for 50 updates with VE and the same eight-GPU benchmark. The comparison uses 40 step times per model. The nanochat W&B runs specify the same vanilla baseline, seed 42, zero initialization, a 1B-token budget, 8 layers of width 512, H100, FA2, no attention VE, 2,048 context and 32,768 tokens per update. nanochat time is the recorded steady step time from each completed run. NextTransformer uses 23 layers of width 1,536, FA3, eight H100s, DDP with sharded optimizer state and 1,048,576 tokens per update. Its registered mHC uses FFN 6,016 and its Standard and Block AttnRes use 6,144. The timing ratios measure total training time per update. Model dimensions, VE and parallelism vary between frameworks.

| Suite | Baseline | mHC | Block AttnRes | mHC time / baseline | AttnRes time / baseline |
|---|---:|---:|---:|---:|---:|
| NextTransformer original Torch | 1.8685 s | 5.6136 s | 2.7853 s | 3.004× | 1.491× |
| NextTransformer fused | 1.8685 s | 2.9049 s | 2.1389 s | 1.555× | 1.145× |
| nanochat fused | 0.0677 s | 0.0937 s | 0.0803 s | 1.385× | 1.186× |

nanochat sources: [baseline](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/a2793a7e), [mhc](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/b4e0525d), [attnres](https://wandb.ai/yibozhong657-none/nanochat-1b/runs/d38f2bd0).
