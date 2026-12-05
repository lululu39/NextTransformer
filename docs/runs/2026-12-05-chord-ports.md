# Chord on fixed-recursive Dense and 4.71B MoE

The fork maintains the original six-control Chord and four Chord heads with disjoint channel reads. Each head has its own position, tangent velocity and six token-dependent controls. The four initial retentions are 0.2, 0.4, 0.6 and 0.8. Both displacement-write gains start at 0.5 independently of retention. Both designs start at zero velocity.

| Backbone | Chord | Four group-local heads |
| --- | --- | --- |
| Dense residual | [Original config](../../configs/residual/chordres_update_soft_force.json) | [Four-head config](../../configs/residual/chordres_channel_groups4_beta_ladder.json) |
| Dense fixed recursive | [Recursive config](../../configs/looped/chord_fixed_recursive.json) | [Four-head recursive config](../../configs/looped/chord_multihead_fixed_recursive.json) |
| MoE d1024-240tpp | [MoE config](../../moe/configs/d1024-240tpp/chord.json) | [Four-head MoE config](../../moe/configs/d1024-240tpp/chord_multihead.json) |

The two Dense residual methods keep their state-dict keys and optimizer grouping. At seed 42 both matched their pre-cleanup counterparts exactly on debug model initialization, logits, and backward gradients. The comparison used nonzero forces and controller weights to exercise velocity. Historical variants, launchers and configurations are available at the [pre-cleanup revision](https://github.com/lululu39/NextTransformer/tree/85e2166721afe4177bda915368d725830c47de18).

## Recursive Dense

The layout has 3 prelude, 9 shared and 3 coda blocks. Two passes over the shared blocks give 24 virtual blocks and 15 physical blocks. Attention windows follow virtual depth. Weights, value embeddings and both Chord sites belong to the physical block. Both h and v cross the pass boundary. The residual path uses the ordinary Chord readout and replaces the native residual, x0 and backout scalars. Width is 1,536, FFN width is 6,144, and context is 2,048. The two cost proofs give +0.077% relative to the Dense compute anchor. [Single head](../../evidence/costs/chord-ports-20261205/chord_fixed_recursive.json) · [Four heads](../../evidence/costs/chord-ports-20261205/chord_multihead_fixed_recursive.json)

## MoE

Both models retain the d1024-240tpp backbone, its truncated-normal initialization, 11 layers, 256 experts, top-4 routing, a 4,096-token context and the native optimizer. Each FSDP block owns its attention and FFN Chord sites. The first acceptance used flat, zero-initialized Adam projections. Current MoE configs use [mHC-aligned initialization and MuonH for the dynamic matrices](2026-12-05-moe-chord-optimizer-alignment.md). The official CPU matmul ledger places both configurations +0.0468% from the MoE anchor. The relative source links under each plugin's `cost_sources/` include shared implementations and kernels in the native cost fingerprint. [Single head](../../moe/evidence/costs/d1024-240tpp/chord.json) · [Four heads](../../moe/evidence/costs/d1024-240tpp/chord_multihead.json)

Training tiles the vocabulary projection and cross-entropy over 1,024 token rows. Each tile computes its contribution to the hidden and head-weight gradients on device. Weight gradients accumulate in FP32. This preserves 8 rows per rank, two accumulation microbatches, 128 rows per update and the native 8-row quantile-balancing groups.

The 8K RULER probe exposed a separate inference allocation. A full batch could request more than 23 GiB for a single FP32 logits tensor. Greedy decoding now runs the native BF16 projection, selects the final position, then converts those scores to FP32. This keeps the original GEMM shape and the exact scores supplied to argmax. Short-task scoring retains the full sequence. [Loss](../../moe/methods/chord/loss.py) · [Model](../../moe/methods/chord/__init__.py) · [Greedy decoder](../../moe/evaluation/generate.py)

## Bounded acceptance

Each configuration used eight devices, seed 42, real packed data and two full optimizer updates with CORE between them. Dense ran all 22 tasks with 32 examples per task. MoE ran all 10 short tasks with 32 examples apiece, both scored RULER lengths and the 8K probe, plus FDA and SWDE, with 64 examples per long entry. This exercises a full batch of 8 prompts per rank. The MoE trainer also ran native BPB and wrote its distributed checkpoints. CPU offload was disabled. These runs measure execution and memory.

| Model | Parameters | Maximum training allocation per rank |
| --- | ---: | ---: |
| Dense recursive Chord | 928,263,106 | 43.43 GiB |
| Dense recursive four-head Chord | 928,263,904 | 43.48 GiB |
| MoE Chord | 4,707,566,786 | 65.66 GiB |
| MoE four-head Chord | 4,707,567,368 | 65.72 GiB |

All eight ranks passed the independent BF16 read and write forward/backward oracles. The read check covers the terminal three-control site and the nonterminal six-control site, at initialization and with nonzero dynamic projections. [Kernel checks](../../tests/test_chordres_update_soft_force.py)

Both final MoE checks peaked at 39.81 GiB per rank in MoE-CORE, including construction of the independent evaluation replica.

The native MoE acceptance command uses the verified resource directory and a fresh scratch output directory.

```bash
torchrun --standalone --nproc-per-node=8 -m moe.train \
  --config moe/configs/d1024-240tpp/chord.json \
  --resources "$MOE_RESOURCES" --output "$SMOKE_OUTPUT" \
  --micro-batch 8 --smoke-steps 2 --smoke-core-step 1 \
  --max-per-task 32 --long-limit 64
```
