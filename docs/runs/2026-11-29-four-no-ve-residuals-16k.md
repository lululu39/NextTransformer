# Matched no-VE residual comparisons through step 16,000

Start four independent seed-42 runs serially after the NeMo implementation selection. Use the previously completed [no-VE Standard Residual](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/dfb6860f) as the shared control.

| Order | No-VE configuration | VE-on comparison | FFN width | Parameters |
|---:|---|---|---:|---:|
| 1 | [mHC](../../configs/residual/mhc_official_no_ve.json) | [mHC, NeMo AutoModel](../../configs/residual/mhc.json) | 6,016 | 749,569,314 |
| 2 | [Static Chord from rest](../../configs/residual/chordres_soft_force_static_zero_no_ve.json) | [Six static coefficients](../../configs/residual/chordres_soft_force_static_zero.json) | 6,144 | 751,829,337 |
| 3 | [Token-dependent Chord from rest](../../configs/residual/chordres_soft_force_zero_no_ve.json) | [Six h-conditioned coefficients](../../configs/residual/chordres_update_soft_force.json) | 6,144 | 752,248,802 |
| 4 | [Block AttnRes](../../configs/residual/attnres_no_ve.json) | [Eight groups, NeMo Triton](../../configs/residual/attnres.json) | 6,144 | 751,901,256 |

Each ablation removes exactly 12 attention value tables and 12 VE gates (603,981,504 parameters). All shared initial weights match the corresponding VE-on parent bitwise. Shared parameters retain their optimizer groups, including the official auxiliary LR. Both Chord configurations inherit tangent projection, update-based soft force (tau 0.05), six coefficients, native zero output projection initialization and fixed zero initial velocity. The static model has 273 control parameters, the dynamic model has 419,738. Fixed zero initial velocity is the fork default.

Use the existing ClimbMix training stream from the beginning for every run, 23 layers of width 1,536, learned input smear, BF16, native FA3, context 2,048, eight H100s, microbatch 8 and eight accumulation rounds (1,048,576 tokens per update). Continue the original 46,875-step LR and weight-decay schedules through step 16,000 (16,777,216,000 tokens per model). The NeMo methods use the fork's CUDA BF16 research backend. The Chord methods use their paired control's original training mode.

Run ordinary validation BPB every 250 updates and full CORE-22 at updates 8,000 and 16,000 with maximum context 2,048 and all questions. Retain both full checkpoints for each model. The queue verifies all 22 task results and both checkpoints before the next model starts. Track the four trainings in [the personal W&B project](https://wandb.ai/yibozhong657-none/nexttransformer-chordres) under the group `no-ve-16k-residuals`.

All four configurations passed their cost fingerprints. Eight-rank sharded preflight checks compare retained parameter initialization and optimizer settings to the actual VE-on controls and exercise finite forward/backward gradients. A first-site hook checks fixed zero velocity in both Chords. A fresh production-shaped three-update preflight precedes each full segment.
