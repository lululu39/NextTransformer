# What can be recovered from velocity at 5K?

Group Delta reduces channel concentration in VelRes-Sum. The larger effective rank of
raw velocity does not translate into a measurable increase in the amount of history
that a linear decoder can recover from the normalized velocity alone. Both models
have a useful second stream by this criterion. Its incremental contribution is
similar overall, with a small shift toward recent writes under Delta.

## Matched checkpoints and samples

This follows the [write-overlap analysis](2027-01-01-velres-memory-overlap.md).
Use the frozen step 5,000 checkpoints, original model configs and dependency locks of
[VelRes-Sum](2026-12-31-velres-simple-g16-alpha-sum.md) (4dea6de6, revision
4ebee99e86bcb7fe80a04e68f2d371bef2ebc9bb) and
[Group Delta](2027-01-01-velres-sum-group-delta.md) (d8999e83, revision
edb5c74d96a617a51225a85f3d899566c0540bee). Both runs used seed 42 and the same
training data and schedule. The periodic BPBs were 0.780598 and 0.781154, respectively.

Use eight H100s, FA3, frozen BF16 inference, batch 8 per rank and 2,048-token rows.
Skip the first 24 validation rows per rank used by the preceding diagnostic. For
each of the next seven batches sample 128 non-BOS positions per row without
replacement, using a CPU generator seeded with 11345 + rank and top-k uniform draws.
All 448 packed sequences were distinct. SHA-256 checks matched input IDs and sampled
positions between models. Allocate the first four batches to fitting, one to
regularization selection, and the final two to scoring. This yields 32,768 / 8,192 /
16,384 token positions from disjoint sets of whole sequences. No language model
parameters, optimizer or data cursors were changed.

## Geometry

Average the following over the 46 post-write sites with equal weights. For effective
rank, center each state across the full 57,344-token sample and compute the exponential
of entropy of its normalized covariance eigenvalues. For concentration, compute
the maximum squared channel or group norm as a fraction of total squared norm within
each token, then average. The 16 groups each contain 96 channels.

| Velocity statistic | Sum | Group Delta |
| --- | ---: | ---: |
| Effective rank before normalization | 408.9 | 461.2 |
| Effective rank after SoftRMSNorm | 539.0 | 546.0 |
| Peak channel share | 10.10% | 7.49% |
| Peak group share | 20.57% | 18.63% |
| Peak channel share, layers 19–21 | 23.95% | 18.41% |
| Peak channel share, last FFN | 96.03% | 97.94% |

The raw rank increased at 42 of 46 sites. After normalization it increased at 30.
The final FFN remains an exception to the reduction in concentration. The mean
largest group share of centered, normalized variance across tokens actually grew
from 10.82% to 11.75%. This statistic weights variation across tokens differently
from the per-token shares above.

## Can the states reconstruct earlier updates?

At each site t use the post-write states to predict the entire 1,536-dimensional
position update at site t minus k. Each attention or FFN counts as one site.

```text
target = alpha[t-k] * F(q[t-k])
x = RMSNorm(h[t])                         m = SoftRMSNorm(v[t], tau=0.05)
gain = R²(concat(x, m)) - R²(x)
```

The target is computed from the actual branch output and scalar step before
position rounding. Reconstructing the next BF16 position from the previous one
matched more than 99.99% of coordinates at every checked site (2–46). Capture the
actual next mixed input q separately, including the final readout. Verify the same
inputs and bitwise identical alpha values on replay.

Fit separate multi-output ridge decoders for each input, site, lag and target
checkpoint. Center inputs and targets and divide by per-channel RMS deviation on
the fit split only. Solve the normal equations using FP32 products with TF32 off
and FP64 Cholesky. Select the penalty on validation MSE from 0.0001, 0.001, 0.01,
0.1, 1 and 10 with the Gram matrix divided by fit sample count. Test R² uses the
fit-set mean as baseline and sums across all standardized output channels and tokens.
The same fitted decoders also supply an energy-weighted score in the original units.
Cyclically shifting joint predictions by 37 test sequences gave negative R² in all
1,036 comparisons including current updates and cross-model targets.

Average over all valid site-lag pairs. The 213 history pairs exclude the current
update. Current updates are a separate positive control. Values below are 100 × R²
or differences in percentage points. The 95% intervals use 2,000 paired bootstrap
draws of 128 whole test sequences and hold the checkpoints and fitted decoders fixed.
They capture test sampling variation only.

| Input or contrast, own history | Sum | Group Delta | Delta minus Sum [95% interval] |
| --- | ---: | ---: | ---: |
| Raw velocity | 43.225 | 42.749 | −0.477 [−0.564, −0.390] |
| Normalized velocity m | 40.380 | 40.386 | +0.006 [−0.094, +0.100] |
| Position x | 43.670 | 44.085 | +0.415 [+0.310, +0.524] |
| Joint x, m | 50.736 | 51.072 | +0.336 [+0.218, +0.450] |
| Incremental gain from m | 7.066 | 6.987 | −0.080 [−0.106, −0.056] |
| Actual next mixed input q | 43.917 | 44.073 | +0.156 [+0.045, +0.269] |

The joint advantage is smaller than the position advantage. Comparing the
normalized velocity alone gives a near tie. The difference in incremental gain
is also small with original target units (−0.030 pp).

| Lag in sublayers | Sites | Sum gain | Delta gain | Difference | Common-target difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 (current) | 46 | 23.66 | 24.07 | +0.410 | +0.178 |
| 1 | 45 | 15.07 | 15.16 | +0.090 | +0.040 |
| 2 | 44 | 8.86 | 8.95 | +0.083 | +0.031 |
| 4 | 42 | 4.08 | 4.14 | +0.060 | −0.001 |
| 8 | 38 | 2.36 | 2.25 | −0.112 | −0.108 |
| 16 | 30 | 3.24 | 2.96 | −0.289 | −0.300 |
| 32 | 14 | 5.59 | 4.58 | −1.015 | −0.956 |

For the common-target comparison, decode each checkpoint's displacements from
both models' features and average the two matched contrasts. This balances target
difficulty but includes cross-model representation alignment. The overall change
in gain is −0.110 pp, and the difference for q is −0.032 pp.

Restricting all lags to the same last 14 sites gives +0.46 pp for lags 1, 2 and 4
and −0.56 pp for lags 8, 16 and 32. The same contrasts in layers 19–21 are +0.88
and −0.63 pp. Long-range information remains accessible in the joint state. At
lag 32 the joint score rises by 0.59 pp while position alone rises by 1.61 pp.

The [overlap analysis](2027-01-01-velres-memory-overlap.md) measured a reverse
write on just 0.009% of nominal write energy in Delta on a separate sample. The
evidence favors a description in terms of attenuating repeated writes. A stronger
claim that Delta increases useful memory capacity would require additional evidence.
Linear probes measure decodability, including information predictable from the same
token and context. They cannot establish how much prior state was causally retained
or how the model uses it for next-token prediction. These are single-seed 5K results.
