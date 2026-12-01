# Half-width energy and cross-group rescaling in Chord

Read-only GPU forwards compared the completed [zero-velocity control](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5) at update 46,875 and the [active lookahead-anchor checkpoint](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/6c82dd35) at update 10,500. Both used the same 128 distinct held-out ClimbMix sequences at the native 2,048-token length. Sampling every 16th position with sequence-dependent offset and excluding BOS gave 16,369 identical token positions per model at each of 46 sublayers. Each network used its own frozen source, native BF16 states, and the registered weights. The measurements describe two checkpoints at different training ages.

## Energy and the shared normalization

The primary partition is channels 0–767 vs 768–1535. We repeated all group measurements with four fixed random balanced partitions. Let x be the actual pre-retraction candidate and h the stored incoming position. For the control, x starts from h. For the anchor model, x starts from the tensor read by the branch. The directional soft-force correction is the original one in each case. Reconstructing the global write matched the stored BF16 hidden state within 0.0024 RMS on every sampled sequence and sublayer. Each rank reproduced the uninstrumented final hidden tensor exactly on its first sequence.

To isolate A's influence through the denominator, hold x_B fixed and revert x_A to h_A. The actual-to-counterfactual scale on B is RMS([h_A, x_B]) / RMS([x_A, x_B]). The statistic pools absolute deviations from one in both directions. The separate relative-radius statistic measures the actual change in each half's RMS relative to the full state's RMS from h to the stored h_next. Both halves can gain energy together in the raw candidate, yielding substantial denominator effects even when their relative energy shares barely move.

| Blocks 1–22, contiguous halves | Standard Chord 46,875 | Lookahead anchor 10,500 |
|---|---:|---:|
| First-half energy share, 5th–95th percentile across tokens and sublayers | 47.32–53.59% | 48.23–53.73% |
| Median range of a single token's first-half energy share across these blocks | 6.75 pp | 5.97 pp |
| Median absolute donor-induced scale change on the other half | 4.71% | 9.80% |
| Median actual change in relative half RMS per sublayer | 0.38% | 0.61% |
| Additional velocity energy removed by separate tangent projections, pooled | 0.195% | 0.078% |

![Energy shares and scaling by sublayer](artifacts/two-sphere-geometry-20261201/group_energy.png)

## Final-block channel concentration

In the standard Chord, median first-half energy rose from 54.30% on entry to block 23 to 98.96% after its attention. Coordinate 215 was the largest on every sampled token there, carrying 97.36% of the energy on average. Removing each token's strongest coordinate before measuring the remaining first-half share brings its median back to 50.82%. At the final block output, coordinate 215 still accounts for 95.64% of energy and 2.72% of token-centered variance.

The anchor model's final position looks balanced in the two contiguous halves (median 46.24% in the first half). Coordinate 903 is in the second half and carries 52.63% of final energy on average. Coordinate 461 is in the first half and carries 45.76%. Together they carry about 98.39% of raw energy but only about 0.99% of the variance after subtracting each coordinate's mean across sampled tokens. For the standard Chord just after the last attention, the 97.36%-energy coordinate contributes only 0.71% of centered variance. Raw squared magnitude and variation between token states support different conclusions. Neither quantity measures the causal contribution to logits or loss.

These observations give little motivation for imposing two fixed equal-radius spheres at every depth. Interior half energies already track closely, and a fixed partition can hide concentration when two large coordinates fall into opposite halves. A global-to-product retraction on the same candidate or a frozen-state tangent reprojection measures geometric differences only. Assessing the effect on training requires a fresh matched run.

[Per-sublayer statistics](artifacts/two-sphere-geometry-20261201/per_site.csv) · [Channel localization](artifacts/two-sphere-geometry-20261201/channels.csv) · [Centered moments](artifacts/two-sphere-geometry-20261201/moments_summary.json) · [Contiguous and random splits by block group](artifacts/two-sphere-geometry-20261201/localization.json) · [Digests and sampling](artifacts/two-sphere-geometry-20261201/provenance.json)
