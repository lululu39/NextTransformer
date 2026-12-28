# Simple VelRes + alpha, fresh 16K prefix

Queue `dense-velres-simple-g16-alpha-16k-seed42` after the 8K endpoint of
[single-stream G16 with a grouped read](2026-12-28-single-stream-g16-dual-step-read.md)
(run `12d189aa`). Check the preceding run's 8K validation, full CORE-22 and
completed checkpoint before the handoff. The new experiment runs an isolated
three-step smoke check first, then starts its formal run from step zero with
a fresh W&B identity. Neither job loads a predecessor checkpoint.

## Reproduction

Use the [original Simple VelRes + alpha](2026-12-28-velres-simple-g16-alpha.md)
run `edcf2cf9` at revision `8ede7e5092eb66eac3f397f2e86cd4e853a27220`.
Use its [preset](../../configs/residual/velres_simple_g16_alpha.json), projection
layout, independent terminal signed read, BF16 kernels, optimizer groups and
dependency lock. Keep seed 42, FA3, the ClimbMix order, 23 layers, width
1,536, FFN 6,144 and context 2,048. Each update uses eight H100s, eight
sequences per microbatch per rank and eight accumulation rounds.
The original data inventory and tokenizer fingerprints match.

Run 16,000 updates (16,777,216,000 input tokens) on the original 46,875-step
learning rate schedule. Record validation BPB and the four gate distributions
every 250 steps including step zero. Evaluate full CORE-22 at steps 8,000
and 16,000. End the training segment after the 16K evaluations and save a
complete resumable checkpoint.
