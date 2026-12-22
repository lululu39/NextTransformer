# MemRes-D

[Default configuration](../../../configs/residual/memres_d_four_band.json) · [0.75 control](../../../configs/residual/memres_d_beta75.json) · [Equations and model](./__init__.py) · [Triton kernels](./kernels.py) · [Tests](../../../tests/test_memres_d.py) · [Audit](../../../evidence/costs/memres-d-standalone/summary.json)

Use [`memres_d_four_band`](../memres_d_four_band/README.md) for new Dense residual-memory experiments. The shared model and kernels live here. The method is a direct subclass of the shared NextTransformer language model. It owns its control projection, reference recurrence and CUDA forward and backward passes. It imports no other residual plugin.

## State and recurrence

Each token carries a position h and a memory m, both of width D. The initial position is the output of the native embedding and smear path. The initial memory is zero.

```text
h₀ = Smear(RMSNorm(Embedding(tokens)))
m₀ = 0
q  = RMSNorm(h + μm)
f  = Branch(q)
U  = α⊥ f⊥ + α∥ f∥
x  = h + U
u  = U − proj_x(U)
bᵢ = βᵢ mᵢ
k  = u / ‖u‖
m′ = b + η (‖u‖ − dot(k,b)) k
h′ = x
```

Split the raw branch output relative to the incoming memory. Each retention gate reads the whole position and scales one contiguous group of 96 channels at D = 1,536. The correction uses a single direction spanning all 16 groups. A zero or numerically collinear displacement skips the correction and keeps b. The terminal FFN only updates the position.

Each of 45 memory writes predicts 20 scalars from the normalized position. The projection starts at zero. The initial lookahead is zero, both positive position steps start at 0.05 and the shared write logit starts at zero. The default initializer sets the 16 retention probabilities to 0.2, 0.4, 0.6 and 0.8 in groups of four. The 0.75 control initializes all retention logits to log(3). The three trainable modulation scales start at 0.01. The final read predicts only the lookahead and two position steps.

## Compatibility

The [0.75 control run](../../../docs/runs/2026-12-22-memres-d-beta75-direct.md) retains its original method ID, state dictionary keys, parameter order and shapes. Use its pinned [training revision](https://github.com/lululu39/NextTransformer/tree/5239f39e9e722b0032fa1a9fee3bc3ddfb340c39) for exact optimizer resumes under the source checks. Its weights load directly into this standalone implementation. The two earlier 8K controls used an additional position normalization after smear. Load those with their [original configurations](../../../docs/runs/2026-12-22-memres-beta-pair-8k.md).

On eight H100s, both implementations loaded the same step-4,000 weights. Logits and cross-entropy matched bitwise on eight 2,048-token development sequences. A separate FSDP check used 256 tokens per rank. The loss and all 395 trainable parameter gradients matched bitwise. At seed 42 all 398 initial tensors and nine optimizer groups matched. Both reference and fused sites were also compared with independent FP64 equations at widths 128 and 1,536, including noncontiguous inputs, zero memory, zero force and the terminal FFN. The maximum sampled relative L2 error was below 0.00243 and the minimum cosine exceeded 0.999997. The variable-length CORE smoke check covered all 22 tasks with at most 32 examples each.

## Experiment archive

The [pre-cleanup tree](https://github.com/lululu39/NextTransformer/tree/57d999480da568d36ab0dfd81a304711c63bcbd2) preserves the earlier hierarchy, ablations, tests and configuration files. See [research baselines and experiment reports](../chordres_flat/README.md). To inspect the archived code without switching the current checkout, use a separate worktree.

```sh
git fetch origin tag archive/memres-experiments-20261222
git worktree add --detach .agent-work/memres-archive archive/memres-experiments-20261222
```

The tag archives source and configuration files only. Short-run weights are not in Git.
