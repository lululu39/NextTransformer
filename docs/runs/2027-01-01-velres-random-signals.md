# Random signals across residual depth

The [previous displacement probes](2027-01-01-memres-d-history-probes.md)
could recover features predictable from token identity or shared context.
Independent random signs provide a test of signal transmission without this source
of predictability. The unit here is the held-out log-loss improvement over a fair
coin, measured in bits. This diagnostic measures recoverability of injected codes
at specified amplitudes. It does not measure the total information or semantic
utility of a hidden state.

## Frozen comparisons

| Pair | Runs | Steps | Difference |
| --- | --- | --- | --- |
| [VelRes-Sum and Group Delta](2027-01-01-velres-sum-group-delta.md) | 4dea6de6 and d8999e83 | 5,000 | 16 local Delta corrections |
| [G16 Momentum and MemRes-D](2027-01-01-memres-d-history-probes.md) | d38158bd and 5f81ee61 | 5,000 and 8,000 | Complementary displacement and one global Delta correction, initial retention 0.75 |
| [B and A+B](2026-12-24-velres-readout-8k.md) | 47487514 and 2833bfe6 | 5,000 and 8,000 | A learned soft projection on the entire candidate velocity, both with explicit readout |

There is no surviving matched checkpoint for projection of the new displacement
alone. These are three separate comparisons. Their baselines differ, so effects
cannot be subtracted across pairs to isolate that projection.

Each run used seed 42 and its pinned environment. Frozen source revisions, in
the same order as the table, were 4ebee99e and edb5c74d, 861e7029 and 5239f39e,
80110073 and 3c8774dd. Use the same 448 validation rows as the previous study,
verified by hashes of packed inputs and sampled positions. On eight H100s each
rank processes seven batches of eight 2,048-token rows. Select 128 non-BOS tokens
per row without replacement. The first four batches fit the probes, the fifth
selects regularization and calibrates logits, and the last two test them on
16,384 positions in 128 held-out rows. No language model updates are involved.

## Geometry and signal design

For all 45 common post-write sites, separately RMS-normalize the two clean states,
center over tokens, and compute the exponential of the entropy of normalized
covariance eigenvalues for h, v and their concatenation. Also evaluate the
block-diagonal reference formed by setting cross-covariance to zero while leaving
both marginal spectra fixed. Report equal-weight means of per-site ranks.

Count attention and FFN separately starting at 1. At sites 5, 12, 19, 26, 33,
38, 41 and 44, inject eight fresh independent Rademacher signs per sampled token.
Draw one 1,536 by 64 Gaussian matrix with seed 1488 and orthonormalize by QR.
Each source gets eight columns. The shared-direction stress test reuses the first
eight columns while keeping the signs independent. Use the same sign and direction
assignments for each model. At injection, h is the pre-write state and U the
full position update. With unit-RMS code c, use

```text
U_test = U + amplitude * c
h02      amplitude = 0.02 RMS(h)
h01      amplitude = 0.01 RMS(h)
u05      amplitude = 0.05 RMS(U)
shared   amplitude = 0.02 RMS(h), same directions at all eight sites
blank    amplitude = 0, same sign labels
```

The perturbation enters before either stream writes. Recompute the method's
memory correction using the perturbed displacement. All later gates, attention
and FFNs adapt normally. In Sum and Group Delta the intervention passes through
the native BF16 branch output by dividing the signal by the token step before
the fused write. For directional methods inject in FP32 directly after step
formation, then round to BF16. Verify unperturbed replay against native writes
on the same rows. Decoders receive no clean reference or paired state difference.

## Scoring

After each injection allow one additional sublayer before reading the states.
The last probe at site 45 has eight packets, with ages of 40, 33, 26, 19, 12,
7, 4 and 1 sublayers. The first five form the distant subset (40 bits), and
the last three the recent subset (24 bits). The new models have another write
at 46, which is excluded for alignment. The q probe uses the actual input of
the following sublayer. Other inputs are RMS-normalized h, v and their
concatenation. The h02 condition includes raw states as a robustness check.

Standardize feature coordinates using the fit set. Fit linear ridge regressions
on sign labels, with FP32 matrix products, TF32 disabled and FP64 Cholesky.
For each eight-bit packet and feature set separately, select the penalty on
mean squared loss from 0.0001, 0.001, 0.01, 0.1, 1 and 10 by validation
log loss after learning one nonnegative logit multiplier per packet on that same
validation split. Evaluate bitwise log loss on untouched test rows.

```text
score = sum over bits of [1 - mean log2(1 + exp(-sign * logit))]
extra = score([h, v]) - score(h)
```

With independent balanced bits the population score of this decoder lower-bounds
the information about the generated bits accessible from the features. A finite
sample score may be negative. Extra is a difference of decoder scores, not a
bound on conditional information. Negative controls also include labels of future
injections and predictions shifted by 37 whole test sequences. Paired intervals
resample the same 128 test rows 4,000 times with replacement. They exclude
training-seed and codebook uncertainty. Signals can propagate via attention to
other tokens and back. Scores quantify the complete forward path to the probed
token, not a velocity-only causal effect.

## Verification

For the two newer checkpoints, realized and intended perturbations at h02 had
mean direction cosine above 0.9998. The largest clean replay relative L2 error
for the older checkpoints was below 0.03% for either state. A layerwise check
compared the injected minus clean position with the known signal one step after
the first intervention. Only this implementation check had access to clean and
perturbed vectors together. It caught a read-only hook on the two older
Momentum and MemRes-D blocks, whose skip inputs live outside the read module.
The retained measurements use a corrected rerun that updates both temporary
activation tensors before the read and skip. An earlier failed attempt at
inverting the older directional gains produced nonfinite values and was excluded.

## Results

At the common post-write site 45, h02 injected eight packets of eight bits.
Each cell shows baseline followed by variant. The interval is for the joint
score change. All entries are bits.

| Models | Step | h | v | Joint | Joint change [95% interval] | Extra from v | q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sum → Group Delta | 5,000 | 2.069 → 2.541 | 1.566 → 3.203 | 2.800 → 4.288 | +1.488 [+1.425, +1.551] | 0.731 → 1.747 | 2.130 → 1.912 |
| Momentum → MemRes-D | 5,000 | 3.728 → 17.570 | 16.412 → 5.846 | 17.295 → 18.317 | +1.022 [+0.926, +1.139] | 13.567 → 0.747 | 2.216 → 6.922 |
| Momentum → MemRes-D | 8,000 | 3.454 → 16.852 | 16.177 → 4.098 | 17.062 → 17.917 | +0.854 [+0.772, +0.947] | 13.608 → 1.064 | 1.974 → 4.299 |
| B → A+B | 5,000 | 8.550 → 8.950 | 16.267 → 8.083 | 17.522 → 18.155 | +0.634 [+0.567, +0.709] | 8.971 → 9.206 | 5.378 → 5.159 |
| B → A+B | 8,000 | 8.623 → 9.961 | 16.210 → 9.474 | 17.302 → 17.921 | +0.620 [+0.563, +0.681] | 8.679 → 7.960 | 5.251 → 5.653 |

Joint scores at the same site under alternate signal conditions and on raw states.

| Models | Step | h01 | u05 | Shared directions | h02 raw states |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sum → Group Delta | 5,000 | 0.434 → 0.772 | 0.703 → 0.883 | 1.823 → 2.718 | 2.585 → 3.732 |
| Momentum → MemRes-D | 5,000 | 12.493 → 15.952 | 12.470 → 15.618 | 14.481 → 17.109 | 17.285 → 18.365 |
| Momentum → MemRes-D | 8,000 | 11.779 → 15.500 | 11.665 → 15.814 | 14.007 → 16.736 | 17.012 → 17.963 |
| B → A+B | 5,000 | 13.249 → 13.720 | 12.822 → 15.427 | 9.653 → 16.626 | 17.494 → 18.202 |
| B → A+B | 8,000 | 13.197 → 13.304 | 12.817 → 15.527 | 9.481 → 15.859 | 17.249 → 17.950 |

Mean clean effective ranks across the 45 common sites.

| Models | Step | h | v | Joint |
| --- | ---: | ---: | ---: | ---: |
| Sum → Group Delta | 5,000 | 532.1 → 527.7 | 544.0 → 550.2 | 747.0 → 756.4 |
| Momentum → MemRes-D | 5,000 | 533.6 → 524.0 | 536.7 → 672.9 | 726.7 → 845.4 |
| Momentum → MemRes-D | 8,000 | 541.0 → 535.5 | 538.8 → 662.1 | 741.6 → 841.4 |
| B → A+B | 5,000 | 531.4 → 532.7 | 540.1 → 625.2 | 718.0 → 833.8 |
| B → A+B | 8,000 | 542.7 → 545.7 | 539.5 → 618.8 | 731.3 → 839.6 |

Largest absolute deviations from zero bits and from 50% accuracy. Blank is
in bits per 64-bit final test. Future and rolled use bits per 8-bit packet.

| Control | Absolute score | Absolute accuracy difference (pp) |
| --- | ---: | ---: |
| blank | 0.00194 | 0.109 |
| future | 0.00017 | 0.060 |
| rolled | 6.05977 | 0.065 |

Rolled predictions keep their original confidence even after the labels are
misaligned. All rolled scores were negative, down to −6.060 bits, with accuracy
near 50%. The calibrated blank and future controls both had scores near zero.
The implementation check on the first packet used differences with a clean
reference on three batches of 1,024 sampled tokens per checkpoint, unlike
the decoders above. One step after that perturbation, the sign agreement of
the differences with the known code exceeded 98.8% in all ten cases.

## What changes

- At 5K Group Delta raises the joint score at site 45 by 1.488 bits. Of that
  change 1.158 bits come from the three most recent packets. The extra score
  from v rises by 1.016 bits. Both patterns persist at half amplitude and on
  reused directions. The improvement shrinks to 0.180 bits for joint decoding
  when dosing at 5% of the displacement. The q score at site 45 falls by
  0.217 bits, while across all readable packet-site pairs the q difference
  is +0.003 bits per packet with a 95% interval of [−0.002, +0.007].
- MemRes-D shifts much of the decodable signal toward h. At 8K the main joint
  improvement is 0.854 bits. The last two packets alone contribute 15.956 of
  its 17.917 bits. Recovery of the five distant packets rises from 0.805 to
  0.876 bits with h02 but falls from 0.184 to 0.092 with u05. The earlier
  improvement on natural distant displacements does not establish a general
  increase in the storage of distant random signals.
- The soft projection of the entire candidate in A+B has a particularly large
  effect when all writes use the same directions. The 8K joint score rises
  from 9.481 to 15.859 bits. With separate directions the gain is 0.620 bits.
  The intervention changes learned features in both streams. A conclusion
  about the projection of new writes alone requires its own trained control.

The raw numbers are sensitive to relative state and step norms. In h02 the
mean of per-batch median signal-to-step RMS at individual injection sites spans
approximately 2% to 49% across these checkpoints. Interpret within-pair effects
alongside u05 and h01. Cross-family totals are particularly sensitive to this
difference. An increase in accessible bits need not improve next-token prediction.

## Why the 5K Sum and Momentum totals differ

The additive rule is similar in both models. The G16 Momentum checkpoint uses
directional position steps, a scalar write rate and a scalar read of raw
velocity. Its retention gates start at 0.75. Sum uses a scalar position step,
grouped writes and signed grouped reads of soft-normalized velocity. Its
retention gates start at 0.5 and the controller observes both streams. These
checkpoints differ in several choices.

A follow-up used the same original inputs, codes, splits and ridge protocol.
Both checkpoints used direct FP32 displacement injection and BF16 writes at the
eight sites. Sum recomputed the fused read from the updated states. The maximum
relative L2 discrepancy in unperturbed write replay was below 0.02% over the two
streams, batches, ranks and injection sites. The new h02 joint scores agree with
the original ones to within 0.002 bit. The following values use the common path.

| Site 45 probe, h02 | Sum | Momentum | Momentum minus Sum [95% paired interval] |
| --- | ---: | ---: | ---: |
| Joint, all eight packets | 2.799 | 17.295 | +14.496 [14.396, 14.582] |
| Joint, sites 41 and 44 only | 2.172 | 15.541 | +13.369 [13.301, 13.429] |
| Joint, first six packets | 0.628 | 1.754 | +1.127 [1.079, 1.173] |
| Joint, first four packets | 0.207 | 0.069 | −0.138 [−0.151, −0.125] |
| Last FFN input q, all eight packets | 2.130 | 2.216 | +0.086 [+0.042, +0.130] |

The last two packets account for 92.2% of the joint gap. They have ages four
and one at the read site. Each contained eight bits. Even under h02 there is
little recovery of the four most distant packets by either model.

| Clean statistic | Sum 41 | Momentum 41 | Sum 44 | Momentum 44 |
| --- | ---: | ---: | ---: | ---: |
| Largest channel share of displacement | 21.2% | 89.8% | 29.9% | 81.5% |
| Largest channel share of updated v | 31.2% | 77.0% | 42.6% | 97.2% |
| Mean write gate | 0.674 | 1.000 | 0.392 | 0.582 |
| Write signal relative to remaining v | 3.43% | 11.38% | 3.31% | 23.00% |

Peak shares average per-token fractions. The last row is a scale proxy,
RMS(eta) times 0.02 RMS(h) divided by RMS of the clean updated velocity with
its largest coordinate zeroed. It averages batch medians, and is independent
of the decoder. Momentum's other coordinates carry a relatively conspicuous
isotropic tag. This motivates a sensitivity test on the same frozen models.

For each token multiply the original random direction coordinatewise by the
absolute clean displacement U, then rescale it back to unit RMS. Keep the
amplitude rule at the intervention site. Under h02 the joint scores become
1.410 and 10.219 bits, a gap of 8.809 bits. Under u05 they change from 0.703
and 12.470 to 0.307 and 4.029 bits. This changes the test signal's direction
and how distinguishable the code vectors are. It demonstrates sensitivity to
the channel profile, without isolating an architectural cause. Neither the
main score nor this sensitivity check establishes a general capacity ratio.
