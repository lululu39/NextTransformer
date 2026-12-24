# Retention controls for full-displacement Momentum

[Original four-band experiment](2026-12-23-memres-g16-additive.md) · [Validation tests](../../tests/test_memres_momentum_gates.py) · [Cost proofs](../../evidence/costs/memres-momentum-gates/summary.json)

Continue [a1023078](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a1023078) on its original [revision 649713d](https://github.com/lululu39/NextTransformer/tree/649713d57002b2c65d7f3c4d87e7741ec4b91545) and W&B ID. Verify the step 4,000 model and all eight optimizer, RNG and data shards before resuming at step 4,001. End at 8,000 with full CORE-22 and a resumable checkpoint. G16-Add is on hold and Single-Raw remains cancelled.

| Order | Configuration | Initial retention | Gates per write | Token-dependent beta | End step | Parameters | FLOPs vs Dense |
|---|---|---|---:|---|---:|---:|---:|
| 1 | [Original G16](../../configs/residual/memres_g16_momentum.json) | Four bands | 16 | Yes | 8,000 | 1,357,198,616 | +0.2910% |
| 2 | [G16 Uniform](../../configs/residual/memres_g16_momentum_beta75.json) | 0.75 | 16 | Yes | 8,000 | 1,357,198,616 | +0.2910% |
| 3 | [G1](../../configs/residual/memres_g1_momentum.json) | 0.75 | 1 | Yes | 2,000 | 1,356,161,141 | +0.1576% |
| 4 | [G4](../../configs/residual/memres_g4_momentum.json) | Four bands | 4 | Yes | 2,000 | 1,356,368,636 | +0.1842% |
| 5 | [G16 Static](../../configs/residual/memres_g16_momentum_static.json) | Four bands | 16 | No | 2,000 | 1,356,092,696 | +0.1488% |

All arms carry a D-dimensional position and zero-initialized D-dimensional memory. Every attention and MLP sublayer reads the same normalized lookahead and computes U with the same parallel and perpendicular position gains. The position accumulates U. The first 45 sublayers also write the full step to memory, with a learned token-dependent eta initialized at 0.5. The last FFN only updates the position.

```text
h_next = h + U
m_next[g] = beta[g] * m[g] + eta * U[g]
```

Each dynamic retention gate reads all 1,536 position channels. The four bands are 0.2, 0.4, 0.6 and 0.8 on successive 384-channel spans. G4 shares a single gate on each span. Four-band G16 starts from the same per-channel values with four independent 96-channel gates in each span. Static keeps all 16 trainable biases per site and removes only their token projection rows. Lookahead, the two position gains and eta stay dynamic throughout.

Compare G1 and G16 Uniform at 2K for granularity under equal starting retention. Compare G4 and Static separately with the four-band reference at 2K. The two 8K runs compare initialization recipes, including both the change in mean and the spread. Use periodic validation BPB and the 8K CORE-22 scores for the long pair.

## Checks and schedule

G16 Uniform reuses the original Momentum kernels. The compact controls use the same fused read with only the required projection rows. The write uses FP32 reductions and matches the reference G16 multiply-add order. The compact gates passed independent FP64 forward and gradient tests at widths 128 and 1,536, along with a bitwise comparison of the position and memory for matching initial rates on nonzero inputs. We checked that static retention is unchanged by a dynamic projection perturbation and that eta still changes.

Eight H100s verified the shared initialization, initial logits, native optimizer groups, 463 variable input shapes in capped CORE-22, and a subsequent synthetic FSDP backward with finite gradients for all 395 trainable tensors for each model. Run each fresh trial from seed 42 on a separate W&B ID after a three-step real-data smoke check with tracking disabled. Use the same locked environment, ClimbMix manifest and tokenizer, BF16, 23 layers, width 1,536, FFN width 6,144, microbatch 8, accumulation 8 and 2,048-token context. Each update processes 1,048,576 tokens. Retain the 46,875-step Muon and AdamW schedule, 40-step warmup and auxiliary AdamW peak of 0.000848528137423857. Validate every 250 steps and checkpoint every 500. Only the two 8K runs reach a full CORE event. Stop the queue after Static.

## Four-band G16 continuation to the native endpoint

On 24 December 2026 at 09:19 Beijing time, the owner extended the queue with one continuation after the 2,000-step Static segment. The target is [G16-Momentum a1023078](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a1023078) with the four initial rates 0.2, 0.4, 0.6 and 0.8. The W&B name retains the historical 2k suffix. The original [649713d](https://github.com/lululu39/NextTransformer/tree/649713d57002b2c65d7f3c4d87e7741ec4b91545) source, configuration and uv.lock remain pinned. G16-Add and Single-Raw stay off the queue.

At 8,000 updates, the four-band checkpoint recorded 0.773585 periodic validation BPB and 23.98 CORE on the 100-point scale. The [uniform 0.75 control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/d38158bd) recorded 0.773275 BPB and 22.94 CORE. The continuation uses the existing four-band checkpoint with 8,388,608,000 input tokens. Before handoff the controller verified the model and eight rank files against their SHA256 digests, all 835 local events against the expected event schedule, the W&B endpoint and run configuration, and the eight data buffers and cursors at 512,000 sequences per rank. An independent local copy of the event history and hard links to the 8K checkpoint preserve the prefix through rolling checkpoint pruning.

Resume at update 8,001 on the original W&B ID, with the existing optimizer and RNG states and the same data order, seed 42, BF16, 8 H100s, 2,048-token context, microbatch 8 and eight accumulation steps. The original 46,875-step Muon and AdamW schedule continues without another warmup or a time cutoff. The remaining 38,875 updates bring the total to 49,152,000,000 tokens. Retain periodic BPB every 250 steps, rolling checkpoints every 500 and full CORE-22 at 16K, 24K, 32K, 40K and 46,875. The controller checks the final resumable checkpoint, separate final train and validation BPB, CORE-22 and cumulative run audit.

## Completed control segments

| Run | 2K validation BPB | 8K validation BPB | 8K CORE ×100 |
|---|---:|---:|---:|
| [G16 four bands](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a1023078) | 0.805479 | 0.773585 | 23.98 |
| [G16 Uniform](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/d38158bd) | 0.804940 | 0.773275 | 22.94 |
| [G1](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/3bfe585d) | 0.807511 | — | — |
| [G4](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/58b5c632) | 0.806118 | — | — |
| [G16 Static](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/0e34482d) | 0.808097 | — | — |

The last three controls ended at 2K. On 24 December 2026, after Static completed, the original G16 run resumed at update 8,001 on the same W&B ID. The controller verified the eight restored cursors, optimizer states and training configuration. See the [Momentum guide](../../nexttransformer/methods/memres_g16_momentum/README.md) for the standalone implementation, compatibility checks and archive.
