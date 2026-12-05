# Full-budget static six-control Chord from rest

Pair the [static six-control model](https://github.com/lululu39/NextTransformer/blob/85e2166721afe4177bda915368d725830c47de18/configs/residual/chordres_soft_force_static_zero.json) with [the completed dynamic zero-start run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5). Both use the same zero initial velocity, simple tangent projection, 12 native attention VE tables and their gates, input smear, zero residual output projections and soft-force tau 0.05. The six per-sublayer coefficients are static across tokens. Only their input-dependent corrections and modulation scales are removed. The 273 retained control entries use the original auxiliary AdamW settings with peak 0.000848528137. All other shared optimizer groups, initializations and the data order match the dynamic control.

Run fresh seed 42 without automatic resume, BF16, 23 layers, width 1536, FFN 6144, 2,048 context, eight H100s, microbatch 8 and accumulation 8. Train for 46,875 updates and 49.152B tokens. Use 40 warmup updates, the original LR and weight-decay schedules, the 250-update BPB cadence, all six scheduled full CORE-22 evaluations and final independent BPB. The [cost proof](../../evidence/costs/chordres-static-six-zero-v1/chordres_soft_force_static_zero.json) gives 1,355,810,841 parameters and 4.683961 GFLOPs per input token (+0.2475% versus the common anchor). The paired dynamic model has 1,356,230,306 parameters and 4.687047 GFLOPs per token.

This run follows the completed 16,000-step validation, CORE and checkpoint of [no-VE Standard Residual](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/dfb6860f). Afterwards the previously queued no-VE dynamic zero-start Chord receives the eight GPUs for its original 16,000-update segment. [VE-off comparison protocol](2026-11-28-no-ve-standard-and-zero-start-chord-16k.md)

## Verified production handoff

Standard completed both full CORE evaluations. Its 16k endpoint reached 0.78792343 BPB and 19.54190 CORE ×100, with retained 8k and 16k checkpoints. Eight GPUs then completed three full-batch preflight updates for the static model. All 351 shared initial parameter tensors and initial logits matched the paired dynamic model. All eight production ranks verified 273 static entries in the native auxiliary group with no token projections, no modulation scales, 12 native VE tables and fixed zero initial velocity. The [static full-budget run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/739875dd) started at step zero with LM loss 10.39769365 and initial validation BPB 3.16874171. Its implementation is frozen at `1bb897e`.

## November 29 status

The owner stopped static Chord at logged update 9,180. The latest complete recovery checkpoint is at update 9,000. The successor queue was paused before the stop. The subsequent GPU work was the [bounded kernel comparison](2026-11-29-residual-kernel-parity.md).
