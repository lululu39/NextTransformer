# Ambient Chord with fixed zero initial velocity

The experiment isolates velocity geometry relative to [single-head Chord](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5). It uses the previously calibrated [zero-start configuration](https://github.com/lululu39/NextTransformer/blob/26ec46f2e61e2216cde878acf79bc3aad79bb16a/configs/residual/chordres_ambient_zero.json) and [fused implementation](https://github.com/lululu39/NextTransformer/tree/26ec46f2e61e2216cde878acf79bc3aad79bb16a/nexttransformer/methods/chordres_ambient_lookup) at the pinned revision with its uv.lock. Every token starts with v = 0. There is no learned initial velocity or projection of the embedding. Each attention and FFN updates the velocity.

    q = N(h + mu v)
    z = Branch(q)
    f = z / sqrt(mean(z^2) + 0.05^2)
    U = alpha_parallel f_parallel + alpha_perp f_perp
    h_next = N(h + U)
    d = h_next - h
    v_next = beta v + gamma_parallel d_parallel + gamma_perp d_perp

Both splits use the incoming v. The lookahead uses its actual RMS. The memory receives the full displacement after position normalization, including its radial component. Flat-HNorm writes U instead. The branch executes once per site.

## Verification

The fixed-shape proof reports 4.683637 GFLOPs per token, 0.241% above the Dense SSSL anchor. On eight H100s, the archived CUDA forward and backward tests passed, including the non-tangent read and the FP64 displacement oracle. The reference projection used IEEE FP32 as in the original test. Training kept the native precision settings. All 443 initialized parameter tensors, their optimizer assignments and initial logits matched the fixed-zero tangent control. A capped CORE-22 evaluation with up to 32 examples per task and a 2,048-token limit was followed by an eight-way FSDP forward and backward on 256 synthetic tokens per rank. All 440 trainable tensors had finite gradients.

## Dense 8K launch

[Ambient Chord, fixed zero initial velocity](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/f63204d0) started from seed 42 on 19 December 2026 at 19:22 Beijing time. The user stopped [Joint Rotation](2026-12-19-dense-joint-rotation.md) to run this comparison. A separate three-update real-data smoke test with W&B disabled ran before the fresh start. It verified the paired initialization on all eight ranks, reduced training loss from 10.397694 to 10.240826 and saved a complete checkpoint.

The resolved model configuration matches the 46,875-step tangent control except for the method. The tokenizer, ClimbMix manifest, training settings and evaluation settings also match. Both models have 1,356,230,306 parameters. All 419,738 residual controls use the native auxiliary AdamW group with peak LR 0.000848528137423857. The 23-layer, width-1,536 Dense backbone keeps attention value embeddings, smear and zero-initialized output projections.

Each of eight H100s accumulates eight microbatches of eight 2,048-token sequences in BF16. The native Muon and AdamW schedule runs on the original 46,875-step horizon with 40 warmup steps. The segment validates every 250 updates, keeps two rolling checkpoints every 500 updates and stops after step 8,000 (8,388,608,000 input tokens), full CORE-22 and a resumable checkpoint.

The user stopped Ambient at 20:46 Beijing time on 19 December 2026 to continue [Chord-flat](2026-12-18-dense-position-and-flat.md). The last logged training update was 2,220. At 2,000 updates the validation BPB was 0.811470, compared with 0.811408 for the fixed-zero tangent control. Neither this short run nor its smoke test retained a checkpoint. Local metrics and the W&B history remain available. The run ended before its first full CORE evaluation.
