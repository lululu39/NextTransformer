# MemRes-D and the recovery of earlier residual updates

## Checkpoints and method

This extends the [VelRes-Sum and Group Delta probes](2027-01-01-velres-history-probes.md).
Compare the uniform initial retention 0.75 versions of [G16 Momentum](2026-12-23-momentum-retention-controls.md)
(d38158bd, 861e702925407490c3a41e1fe3642a4b349c4a7c) and
[MemRes-D](2026-12-22-memres-d-beta75-direct.md) (5f81ee61,
5239f39e9e722b0032fa1a9fee3bc3ddfb340c39) at steps 5,000 and 8,000.
The training settings, seed 42, model settings apart from method ID, data and
tokenizer hashes match. The [four-band MemRes-D](2026-12-22-memres-d-four-band.md)
endpoint (214ba14f, ac3381598987c2d170be6550bc79bc5126999206) is descriptive
only. Four-band Momentum stopped at 24K and only the 46,875 checkpoint remains
for four-band MemRes-D.

All runs use the raw mixed read q = RMSNorm(h + mu v). Both compute the same form
of position update U from learned parallel and perpendicular gains. Let p = beta v
be the retained memory. The two write rules are

```text
Momentum    v_next = p + eta U
MemRes-D    k = U - proj_(h + U)(U)
            v_next = p + eta (1 - dot(p,k)/dot(k,k)) k
```

MemRes-D skips negligible keys. There are two changes together, the complementary
projection and the full-width Delta correction. Attribution to one of these
components requires an additional matched comparison. The current Group Delta
uses 16 local corrections on the unprojected displacement and a different read.

Use each run's locked environment with eight H100s and frozen BF16 inference.
The original 448 packed rows of 2,048 tokens and their 128 sampled positions per row
matched the previous study by hash. Use the same fit, tune and held-out sets of
256, 64 and 128 rows and the same ridge grid, preprocessing and paired bootstrap.
The last FFN only updates position. Test 45 writes, giving 207 valid history
site-lag pairs plus 45 current-write controls. The target is the full 1,536-D FP32
position displacement before position rounding or complementary projection.
Replaying the writes from the recorded branch outputs, gates and prior states
matched over 99.97% of position coordinates after rounding. Velocity relative L2
error stayed below 0.23% per rank, batch and site including BF16 storage rounding.

## Geometry and write behavior

Effective ranks use centered covariance entropy, computed independently by site
and then averaged. The normalized diagnostic applies SoftRMSNorm with tau 0.05 to
v for comparability with the earlier study. The old forward pass reads raw v.
Peak shares are averages of per-token maximum squared energy fractions.

| Step | Model | Raw v rank | Normalized v rank | Peak channel | Peak group |
| ---: | --- | ---: | ---: | ---: | ---: |
| 5,000 | mom | 414.0 | 537.0 | 11.95% | 18.12% |
| 5,000 | delta | 637.8 | 673.5 | 10.46% | 17.16% |
| 8,000 | mom | 390.8 | 539.5 | 11.63% | 18.14% |
| 8,000 | delta | 619.6 | 662.6 | 10.25% | 17.31% |
| 46,875 | four | 607.7 | 687.6 | 10.62% | 19.69% |

Across writes 2–45 the coefficient of k was negative 3,924 times at 5K and 821
times at 8K out of 2,523,136 observations each. The four-band endpoint had eight
such cases. These are token-site frequencies, distinct from write-energy shares.
The first write starts from zero memory.

## Linear reconstruction

Report 100 × held-out R². v uses the normalized memory. Gain is the score for
the joint normalized states minus the score for normalized h. Raw gain repeats
this calculation on the actual stored states. q is the observed next mixed input.
The history mean excludes lag zero. Recent uses lags 1, 2 and 4, distant uses
8, 16 and 32, counting attention and FFN separately. Average all valid site-lag
pairs equally. The first difference compares each model on its own displacements.
The last column averages contrasts holding the target model fixed, once for each
possible target. Intervals use 2,000 paired resamples of whole test sequences,
conditional on the fitted decoders and the single training seed.

| Step | Metric | Range | Momentum | MemRes-D | Difference | Common-target difference [95% interval] |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 5,000 | v | recent | 49.320 | 42.735 | -6.585 | -6.325 [-6.372, -6.268] |
| 5,000 | v | distant | 27.233 | 32.795 | +5.562 | +3.753 [+3.676, +3.834] |
| 5,000 | v | history | 40.891 | 38.942 | -1.949 | -2.479 [-2.530, -2.420] |
| 5,000 | gain | recent | 10.040 | 10.923 | +0.884 | +0.451 [+0.433, +0.470] |
| 5,000 | gain | distant | 2.148 | 2.771 | +0.622 | +0.358 [+0.336, +0.381] |
| 5,000 | gain | history | 7.028 | 7.812 | +0.784 | +0.415 [+0.400, +0.433] |
| 5,000 | raw_gain | history | 7.577 | 7.936 | +0.359 | +0.173 [+0.149, +0.198] |
| 5,000 | q | history | 43.900 | 47.482 | +3.582 | +0.700 [+0.685, +0.716] |
| 8,000 | v | recent | 48.404 | 42.196 | -6.207 | -5.974 [-6.024, -5.915] |
| 8,000 | v | distant | 26.885 | 33.004 | +6.119 | +4.245 [+4.166, +4.327] |
| 8,000 | v | history | 40.191 | 38.688 | -1.503 | -2.074 [-2.126, -2.014] |
| 8,000 | gain | recent | 9.895 | 10.447 | +0.552 | +0.159 [+0.139, +0.179] |
| 8,000 | gain | distant | 2.041 | 2.876 | +0.835 | +0.485 [+0.458, +0.515] |
| 8,000 | gain | history | 6.897 | 7.557 | +0.660 | +0.283 [+0.268, +0.301] |
| 8,000 | raw_gain | history | 7.538 | 7.661 | +0.124 | -0.002 [-0.030, +0.025] |
| 8,000 | q | history | 43.470 | 47.013 | +3.543 | +0.691 [+0.673, +0.710] |

| Lag | 5K v difference | 5K gain difference | 8K v difference | 8K gain difference |
| ---: | ---: | ---: | ---: | ---: |
| 0 | -6.613 | +2.651 | -7.324 | +1.118 |
| 1 | -8.045 | +1.620 | -7.995 | +1.060 |
| 2 | -5.608 | +0.994 | -5.342 | +0.570 |
| 4 | -6.041 | -0.023 | -5.196 | -0.012 |
| 8 | -0.404 | -0.055 | +0.395 | +0.120 |
| 16 | +9.178 | +1.047 | +9.599 | +1.299 |
| 32 | +14.478 | +1.602 | +14.648 | +1.837 |

Fixing the probe positions to the last 13 writes for every lag, recent and
distant gain differences are +1.512 and +1.031 pp at 5K,
and +0.908 and +1.189 pp at 8K. The four-band endpoint on
its own scores 38.11 for normalized v, 52.64 for the joint state and 45.63
for q. Its history gain is 6.97 pp on normalized inputs and 7.08 pp
on stored inputs.

## Interpretation

Both 5K and 8K show a shift toward more distant displacements when decoding from
v alone. The largest differences occur at lags 16 and 32. The incremental gain
beyond h on distant targets also increases with both the raw and the normalized
probes. The direction survives testing on the same two sets of targets across
models. The previous Group Delta study restricted to these same 45 sites gave
a change of −0.32 pp for distant gain at 5K.

The size of the overall effect depends on the features and targets. At 8K the
raw-state gain difference falls to −0.002 pp on common targets. This is evidence
for a different allocation across depth. Linear recovery may include predictable
structure from shared context. It does not establish causal retention, a larger
total useful memory or a language modeling improvement. The matched validation BPBs
for Momentum and MemRes-D were 0.781315 vs 0.781828 at 5K and 0.773275 vs 0.773643
at 8K.
