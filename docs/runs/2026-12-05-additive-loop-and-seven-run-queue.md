# Pure additive fixed recursion and the seven-run comparison

The pure additive control uses the fixed-recursive Dense shell, with an attention residual followed by an FFN residual at every virtual block. The 3 + 9×2 + 3 traversal reuses the physical core weights and value embeddings. Attention windows follow virtual depth. The method adds no parameters, freezes the native residual/x0/backout coefficients and reads out the final hidden state directly. It preserves the native smear, attention, FFN, initialization and optimizer. The fixed-recursive calibration retained the initial FFN width 6144 at −0.2081% versus the Dense compute anchor (927,990,968 total parameters including the frozen coefficients). [Config](../../configs/looped/residual_standard_fixed_recursive.json) · [Cost proof](../../evidence/costs/recursive-additive/residual_standard_fixed_recursive.json)

The bounded check used eight devices. The native trainer completed two full optimizer updates with CORE-22 between them (32 examples per task). An independent eight-rank FSDP forward/backward passed. The debug test also compares hidden states and gradients with the native additive control expanded to virtual depth and tied back to its physical parameters. [Regression test](../../tests/test_recursive_residuals.py)

| Order | Track | Method | Updates |
| ---: | --- | --- | ---: |
| 1 | d1024-240tpp MoE | Chord | 64,973 |
| 2 | d1024-240tpp MoE | Four-head group-local Chord | 64,973 |
| 3 | Dense fixed-recursive | Chord | 46,875 |
| 4 | Dense fixed-recursive | Four-head group-local Chord | 46,875 |
| 5 | Dense fixed-recursive | Standard additive residual | 46,875 |
| 6 | Dense fixed-recursive | Block AttnRes | 46,875 |
| 7 | Dense fixed-recursive | mHC | 46,875 |

The MoE runs use the mHC-aligned controller and the official full-resource manifest. All seven start from seed 42 and use full native evaluation schedules. The final two Dense runs select the validated NeMo research backends at full training budget. [MoE settings](2026-12-05-moe-chord-optimizer-alignment.md) · [Loop residual calibration](2026-12-05-fixed-recursive-residuals.md)
