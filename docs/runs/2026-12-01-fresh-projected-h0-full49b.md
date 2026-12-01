# Fresh projected-h0 Chord run through 46,875 updates

This independent run starts at step zero with seed 42 on the original ClimbMix stream. The earlier projected-h0 experiment stopped at logged step 3,340. The new run has a separate optimizer, data cursor, output directory and W&B ID. [Fresh run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/36303bf6) · [Earlier projected-h0 experiment](2026-11-26-projected-h0-official-lr-49b.md)

At each token the initial velocity is the tangent projection of Wv applied to normalized post-smear h0. Wv is a zero-initialized, bias-free 1,536 × 1,536 Muon matrix with 2,359,296 parameters. The Chord update uses six h-conditioned controls, update-based soft force with τ = 0.05, a spherical position and tangent velocity. The 23-layer model has 1,358,589,602 parameters and native attention value embeddings. The full-budget comparison includes the [fixed-zero control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5) and [token-lookup control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/3ac13380).

The frozen source revision is `e72c4396340e`. The model configuration, training wrapper, uv lock, optimizer groups, data manifest, tokenizer and training and evaluation arguments match the earlier projected-h0 run after normalizing local output and checkout paths. Eight H100 ranks train in BF16 with 2,048-token context, eight sequences per rank and eight accumulation rounds. Each update consumes 1,048,576 input tokens. The formal schedule has 40 warmup updates, a total of 49,152,000,000 tokens, 189 periodic validations, six CORE-22 events and independent final BPB evaluation. [Frozen configuration](https://github.com/lululu39/NextTransformer/blob/e72c4396340e/configs/residual/chordres_soft_force_h0_velocity.json)

## Verified launch

The separate eight-rank preflight completed three full-batch optimizer updates, including finite gradients for Wv and a complete checkpoint. All 443 shared tensors and the initial logits matched the zero-velocity control. The production run started independently with `--resume never`. All eight first-update receipts confirmed fresh initialization, the auxiliary AdamW peak LR of 0.000848528137 and the Wv Muon peak LR of 0.028284271247. Step-zero validation BPB was 3.16874171. The first production update had training CE 10.39769365 and gradient norm 0.421289.

## Owner-requested handoff

The owner stopped this run after logged update 630 to give the eight GPUs to the [direct velocity drift screen](2026-12-01-chord-velocity-drift-2k.md). The complete eight-rank checkpoint at step 500 was retained.
