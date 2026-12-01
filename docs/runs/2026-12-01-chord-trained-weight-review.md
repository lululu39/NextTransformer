# Reviewing the trained zero-velocity Chord checkpoint

This study uses the completed seed-42 [default NextTransformer Chord run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5) at update 46,875. All predictions come from independent read-only GPU replicas. The forward path uses the frozen training implementation and 2,048-token ClimbMix validation examples. None of the interventions fits model weights by gradient descent. The endpoint’s [previous activation measurements](2026-12-01-chord-two-sphere-geometry.md) identified coordinate 215 before these tests.

## The dominant coordinate at the LM head

The readout projects the normalized final position through a bias-free linear map, then soft-caps its logits with 15 × tanh(logit / 15). At the output head, multiplying a constant coordinate by its column of unembedding weights supplies an additive vocabulary-dependent pre-softcap offset. The constant (38.30 before BF16 rounding) was estimated on an earlier disjoint panel. The second and third rows below change the post-RMSNorm coordinate and preserve the other 1,535 head inputs. Zeroing it before RMSNorm also changes the scale of those other inputs.

| Held-out readout intervention | CE, panel A | ΔCE, panel A | ΔCE, panel B |
|---|---:|---:|---:|
| Native | 2.072882 | +0.000000 | +0.000000 |
| Fix coordinate 215 to the independent mean | 2.073182 | +0.000300 | +0.000294 |
| Zero coordinate 215 after final normalization | 3.049489 | +0.976607 | +0.996991 |
| Zero coordinate 215 before final normalization | 6.558994 | +4.486112 | — |

The coordinate accounts for 95.64% of final-state energy and 2.72% of centered variance on the earlier activation panel. In the current checkpoint, row 215 has the largest RMS in both output projections of blocks 22 and 23. At the final attention output its RMS is 0.350 versus the median row’s 0.115. In contrast, column 215 has the smallest RMS among all 1,536 LM-head columns (0.177 versus a median of 0.356). Its vocabulary entries have mean −0.160 and standard deviation 0.075. Keeping only the uniform component of this column raised CE by 0.96581 on panel B. Keeping only the vocabulary-dependent centered component raised CE by 0.53561. A uniform term before the tanh softcap can affect probabilities. These changes are not additive.

The frozen readout thus uses the approximately constant signal. Its location in the residual state suggests a matched architectural test of a zero-initialized vocabulary bias immediately before the softcap. That comparison would ask whether a dedicated bias reduces the need for a dominant coordinate and improves validation. A benefit from such retraining has not been measured.

## Which controls actually affect predictions?

Each of the six h-dependent coefficients was independently replaced, at every site that consumes it, by that site’s calibration mean. The other coefficient functions stayed intact and responded to the changed trajectory. Means were fitted on 262,144 positions preceding the two held-out panels. These interventions change trained functions and include downstream propagation, so their loss shifts measure dependence, not attainable from-scratch model rankings.

| Effective coefficient fixed across tokens | ΔCE on panel A | Paired 95% interval |
|---|---:|---:|
| mu | +0.2108 | [+0.1987, +0.2245] |
| alpha_perp | +2.0229 | [+1.9403, +2.1054] |
| alpha_parallel | +0.1033 | [+0.0966, +0.1106] |
| beta | +0.0182 | [+0.0169, +0.0196] |
| gamma_parallel | +0.0536 | [+0.0516, +0.0555] |
| gamma_perp | +0.0890 | [+0.0824, +0.0960] |

On independent panel B, fixing just the perpendicular position gain in blocks 1–11 raised CE by 1.77616. Fixing it in blocks 12–22 raised CE by 0.33539. Fixing it only in the final block raised CE by 0.04690. Each uses the same calibration constants. At every modified site, a separate check on identical hidden inputs verified the intended coefficient and bitwise equality of the other five effective outputs. Zeroing the parallel step at all sites raised CE by 1.28376. Tying it to the perpendicular step raised CE by 6.02316 on the same panel.

## Lookahead and the realized direction

On 16,364 non-BOS token positions of panel A, the real next position was closer to the actual branch input p than to h on 3.57% of token–sublayer observations, pooling the 45 sites after the fixed-zero first attention. The cosine between p − h and h_next − h had median 0.0382, and the offset-to-realized-movement RMS ratio had median 1.641. Distances here compare the actual BF16 positions and native normalized branch read. Lookahead can improve where a branch reads even when that location poorly predicts the next position.

Perpendicular components held a median 95.21% of the unscaled force energy and 99.82% of its directionally scaled pre-retraction energy over the same observations. Typical vector magnitude alone would underestimate dependence on the parallel path, as shown by its direct held-out interventions.

## Checks for simple inference improvements

The calibration sample selected the original settings on all three one-dimensional grids. Post-softcap temperatures ranged from 0.90 to 1.10, readout-column scales from 0.8 to 1.2, and perpendicular-gain modulation scales from 0.9 to 1.1. The last rescales each site’s raw dynamic correction about its fitted mean before softplus. Every non-native grid point also had higher loss on its held-out panel. This bounds the search to those settings.

Panel A consists of rows 16–31 of each of eight validation stream shards, and panel B uses new rows 32–47. Each panel has 128 distinct packed sequences. The readout and modulation grids select on rows 0–3 from the same eight shards. CE is nats per positive-byte target over the first 2,047 next-token targets per sequence. BPB uses their summed byte lengths. Panel A had 261,874 such targets and panel B had 261,859. The readout exactly matched the checked native logits on each GPU. The original test-row loss was recovered after restoring the model at the end of each intervention suite. An initial localization pass addressed the adjacent step-bias index and was discarded. All reported localization results use the corrected index and an identical-input check of the five untouched coefficients. The intervals resample paired sequences 4,000 times and do not estimate training-seed variation.

[Held-out scores and confidence intervals](artifacts/chord-trained-weights-20261201/summary.json) · [Localization and scale checks](artifacts/chord-trained-weights-20261201/local_summary.json) · [Parallel-step interventions](artifacts/chord-trained-weights-20261201/parallel_summary.json) · [Actual movement by site](artifacts/chord-trained-weights-20261201/movement_by_site.csv) · [Provenance](artifacts/chord-trained-weights-20261201/provenance.json)
