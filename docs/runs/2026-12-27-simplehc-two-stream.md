# Two-stream SimpleHC on the Dense 8K protocol

The [two-stream preset](../../configs/residual/simplehc_2stream.json)
uses the existing SimpleHC implementation. Only the stream count changes
from the [official four-stream preset](../../configs/residual/simplehc.json).
Keep K = 4 sublayers per gate input, projection initialization std 0.006,
gate scale 0.01, zero biases, replicated embeddings and a summed readout.
Use the same local BF16 and FA3 execution as the VelRes controls. Keep the
reference residual operator for formal admission. The [cost record](../../evidence/costs/simplehc-2/simplehc.json)
counts 1,356,376,092 parameters and +0.1753% FLOPs versus the shared anchor.

Use the 23-layer, 1,536-wide backbone, 6,144-wide FFN and 12 value tables.
Start from seed 42 at the beginning of ClimbMix. Use eight H100s, eight
2,048-token sequences per rank and eight accumulation rounds. Keep the
46,875-step optimizer schedule. Run the three-update smoke check separately,
then train from scratch through step 8,000 with periodic BPB every 250 steps,
the 2K snapshot and the resumable 8K checkpoint after full CORE-22.
Preflight checked matching shared weights, all 22 tasks with capped examples,
and sharded forward and backward on eight ranks at the full context length.

Compare with the same 8K milestones of signed VelRes and the published
four-stream run. Its published run used SDPA on 16 ranks and a different
prepared-resource manifest, so the two stream counts also differ in execution.

The previous fixed-β = 1 single-gain trial was stopped and its curve and
checkpoints discarded by request. After SimpleHC, start that same single-gain
configuration in a fresh run for 8K. The dynamic single-gain and nonnegative
read proposals are withdrawn. The fixed-β = 0 control and MoE VelRes follow.

## Fast restart

The [reference run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/b0f21837)
stopped by request at logged update 1,260. Its last complete checkpoint was
at 1,000. The [fresh run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a3f125f8)
starts at step zero with `--research --speedups simplehc_fast --resume never`
on the original training revision `18123e46acc08b7c70628d0811f9f194d59d7d9a`.
The model, seed, data, optimizer, batch, schedule, 8K stop and evaluations
are unchanged. The fused training operator changes BF16 rounding and is
research-only. Evaluation uses the upstream reference path.

The eight-rank nonzero-branch check measured minimum hidden cosine 0.9999798
and gate-gradient cosine 0.9999316 against the reference. The largest absolute
CE difference was 0.00001336. Capped CORE-22 and sharded backward passed.
The three-update full-batch smoke test recorded 25 fast calls per rank
(one DDP warmup and 24 microbatches). The launcher also checks the difference
in the upstream dispatch counter across every optimizer update.

## Continuation to 24K on December 28

The fast two-stream run reached step 8,000 with periodic validation BPB
0.7777666 and CORE-22 × 100 of 22.6202. After the owner stopped the fixed
β = 0 trial at logged step 3,380 and requested removal of its checkpoints,
resume [the same SimpleHC run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a3f125f8)
from step 8,000. Keep the original 2K and 8K snapshots, training revision
`18123e46acc08b7c70628d0811f9f194d59d7d9a`, two streams, K = 4, research
mode, and `simplehc_fast`. Restore all eight data cursors, optimizer states
and RNGs. Use the original 46,875-step schedule through update 24,000
(25,165,824,000 input tokens). Full CORE-22 runs at steps 16,000 and
24,000. The original MoE VelRes job follows this extension.

## Full continuation queued December 31

[VelRes-Sum](2026-12-31-velres-simple-g16-alpha-sum.md) is the current
job. Its successor is the [two-stream Fast run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a3f125f8).
The earlier segment was interrupted at step 11,000 with validation BPB
0.772089301. The completion manifest for step 11,000, all nine payload
checksums, the local tracker and the online W&B step agree. The last
clean segment status still reports 8,000. The controller explicitly
selects the newer complete checkpoint.

The first resumed update is 11,001. The target is 46,875, leaving
35,875 updates (37,617,664,000 tokens). Keep the [original training
revision and dependency lock](https://github.com/lululu39/NextTransformer/tree/18123e46acc08b7c70628d0811f9f194d59d7d9a),
seed 42, BF16, FA3, research mode, and exactly `--speedups simplehc_fast`.
Each of the eight ranks restores its RNG and optimizer shard and its
704,000-row data cursor. The global sequence cursor is 5,632,000.
The original data order, 2,048-token context, global batch of 1,048,576
tokens and Muon/AdamW schedule continue. Remaining CORE-22 milestones
are 16K, 24K, 32K, 40K and the endpoint. The previous 24K stopping
condition is removed. This queue ends after SimpleHC.

The controller was registered at 21:36 Beijing time and waits for the
predecessor to exit and the eight assigned GPUs to be handed over.
Actual rank restoration and W&B resume are checked at startup.
