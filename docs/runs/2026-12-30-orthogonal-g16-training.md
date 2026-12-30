# Orthogonal G16 training on ClimbMix

[Run 027113e2](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/027113e2) started from scratch on 2026-12-30 at 19:32 Beijing time. The [BF16 G16 control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/5ac0b41b) uses the same training and evaluation schedule, seed, data manifest and tokenizer.

## Design

The [kernel report](2026-12-30-orthogonal-g16.md) gives the equations and accuracy checks. This run combines orthogonal mixing of the retained state with four independent learned gate scales per sublayer. The comparison with the control measures their joint effect.

- Method `single_stream_g16_orthogonal`, 16 groups of 96 channels. Each attention or FFN sublayer starts with A = 0, Q = I and all four scales at 0.01. The initial gate values are β = 0.99, μ = η = 1 and α = 0.05.
- The FP32 Cayley solve supplies ΔQ for all eight accumulation rounds. The fused write uses BF16 tensor cores for ΔQ @ V, FP32 accumulation and a BF16 output.
- Formal admission passed with 1,359,286,926 parameters and 0.660% more calibrated FLOPs than the Dense reference. The model has 23 layers, width 1536 and FFN width 6144.

## Protocol

- [Frozen revision 7d29abe](https://github.com/lululu39/NextTransformer/tree/7d29abe4328396cab1f26c61645c8bd4cabd3d4a) with its [dependency lock](https://github.com/lululu39/NextTransformer/blob/7d29abe4328396cab1f26c61645c8bd4cabd3d4a/uv.lock). ClimbMix manifest SHA-256 `7f37aebc75cf8b451fd9c9a1b19d71a6012f7f94678bf5dfbcb23aa12f6c5474`.
- Seed 42, eight H100 GPUs, FA3, BF16. Each update processes 8 sequences per GPU × 2,048 tokens × 8 GPUs × 8 accumulation rounds. The budget is 46,875 updates or 49.152B tokens.
- Native Muon/AdamW recipe with 40 warmup steps, 65% warmdown and a final LR fraction of 0.05. The new A matrices use the residual auxiliary AdamW group.
- BPB every 250 steps on 41,943,040 tokens. Each validation records gate distributions, distance from identity and orthogonality error for all 46 sites. Full CORE-22 runs at 8K, 16K, 24K, 32K, 40K and 46,875.

## Startup measurements

Step 0 BPB matched the control at 3.1687400842065934. All 46 rotations were exactly identity. All eight ranks recorded finite nonzero gradients and updated all 46 A matrices on the first step. At the step 20 log, training CE was 5.952916, throughput was 544,582 tokens/s, theoretical MFU was 32.37% and peak allocated GPU memory was 42.81 GiB. These are early training measurements and exclude validation and checkpoint time.
