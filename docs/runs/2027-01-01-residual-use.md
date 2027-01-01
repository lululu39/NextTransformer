# Residual history that later layers can use

Across 14 Dense checkpoints, a large shared component often coexists with useful
differences between states. These measurements do not establish a shared failure of existing residual designs.
The four-stream checkpoints show no general collapse to one effective stream.
Two-stream SimpleHC also depends on distinctions within the pair. A geometrically
small contribution can matter to the trained network, and a rank diagnostic alone
cannot show how many states a model needs.

[Measurements and checkpoint IDs](../velres/2027-01-01/) ·
[Signed retention training control](2026-12-27-velres-fixed-beta.md) ·
[Random signal controls](2027-01-01-velres-random-signals.md)

## Questions and tests

1. Do branch inputs repeat? Measure cosine between the normalized inputs of
   consecutive attention and FFN sublayers. Inspect the state slots at three cuts.
2. Does a future prediction depend on distinctions that are absent from the
   immediate read? Keep the first read unchanged, then partially remove those
   distinctions from the residual path. Score next-token BPB.
3. How many different combinations of earlier states reach future reads? Freeze
   the observed routing coefficients and track just the old contribution over
   ten reads. Remove a fraction of the components beyond rank one or two.
4. What does grouped retention add? Measure survival along the direct skip and
   test fixed relative preferences with each token's mean gate preserved.

All BPB changes below are **1,000 × (edited BPB − original BPB)**. Positive means
the frozen predictor got worse. The edits test sensitivity of existing weights.
Only matched training can establish whether a new architecture is better.

## Does redundancy predict worse outcomes?

For a descriptive check, compare all ten multi-state endpoints using the same
192-row BPB sample, original CORE and the [three-task text variant](2027-01-01-core-candidate-text.md).
Excluding the single-stream control avoids assigning an arbitrary inter-stream cosine to it.
Across these ten points, the Spearman correlations of absolute state cosine with BPB,
CORE and text-variant CORE are −0.50, −0.12 and −0.04 respectively. The negative
BPB sign goes against the simple hypothesis that overlap is harmful. Restricting
to two-state endpoints gives −0.37 for BPB, with a leave-one-model-out range of
−0.90 to +0.10. These models share data, many share code, and there is one seed.
The comparisons can challenge a proposed rule but cannot identify a causal effect.

Branch input repetition is a separate question. Adjacent input cosine correlates
with CORE at −0.67 and with text-variant CORE at −0.62 in the full multi-state set.
Cosine at a gap of eight sublayers gives −0.58 and −0.66. These are exploratory
associations across a small family of models. They were examined after observing
the checkpoints. The 192-row BPB correlation is only +0.24 for adjacent reads and
−0.16 at gap eight. A shared input direction can coexist with genuinely different
functions of the same input. In particular no branch was shown to be wasted.

## The states are correlated and their differences matter

Each cut follows 12, 24 or 36 residual updates, counting attention and FFN
separately. For every token, normalize each state vector to unit length and
measure the exponential of the entropy of the normalized Gram eigenvalues.
A value of one means a single direction. The table averages the three cuts.
AttnRes has 3, 5 and 7 sources there, including the current partial sum.
The slot cosine is the mean absolute off-diagonal cosine. The adjacent input
cosine averages the 45 consecutive pairs of actual branch inputs.

| Model | Slots | Slot cosine | Effective rank | Adjacent input cosine | BPB change | Replication |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 1 | — | 1.00 | 0.962 | — | — |
| HC-4 | 4 | 0.449 | 2.84 | 0.674 | 27.53 | 28.39 |
| mHC-4 | 4 | 0.616 | 2.24 | 0.779 | 1.45 | 1.42 |
| SimpleHC-4 | 4 | 0.460 | 2.98 | 0.793 | 2.36 | 2.27 |
| Block AttnRes | 3/5/7 | 0.304 | 4.08 | 0.808 | 6.33 | 6.24 |
| VelRes-Sum | 2 | 0.583 | 1.63 | 0.729 | 2.95 | 2.85 |
| Signed VelRes | 2 | 0.629 | 1.61 | 0.758 | 1.54 | 1.47 |
| MemRes-D | 2 | 0.095 | 1.98 | 0.785 | 3.30 | — |
| ChordRes | 2 | 0.000 | 2.00 | 0.856 | 2.72 | — |
| MH-Chord | 2 | 0.000 | 2.00 | 0.717 | 3.25 | — |
| Flat Chord | 2 | 0.718 | 1.49 | 0.857 | 1.96 | — |
| SimpleHC-2 (20K) | 2 | 0.540 | 1.71 | 0.809 | 1.81 | 1.76 |
| Momentum (20K) | 2 | 0.663 | 1.56 | 0.784 | 2.11 | — |
| VelRes-Sum (20K) | 2 | 0.610 | 1.61 | 0.743 | 2.08 | 2.14 |

The BPB column measures a single edit, averaged over three separate runs. For
each source x and the actual first branch input direction q at the cut, use

```text
d = x - q dot(q, x)      with q scaled to unit Euclidean norm
x_edited = x - 0.25 d
```

The branch receives its original input, and its current write gates remain
unchanged. Subsequent computations run normally. For SimpleHC the group-entry
gates remain fixed for their four reads, with later base mixtures computed from
the edited states. For AttnRes the edited sources and normalized keys persist.
For velocity models the first update can use the changed memory in a directional
write. This measures all downstream dependence, including gate changes. The
standard single-stream read has no independent direction to remove. No score is
imputed to it.

Rotating the removed component by a fixed permutation of 379 channels gives
a control of the same perturbation norm before any renormalization. This can
also harm predictions. For example, the mean directed vs permuted changes are
6.33 vs 2.51 for AttnRes and 2.95 vs 5.82 for Sum. Thus generic perturbation
sensitivity contributes to these scores. Compare within a checkpoint. Different
state geometries give different edit sizes.

HC is a specific outlier. After 36 writes, the directed change is +79.59,
versus +5.08 for the channel permutation. All 192 rows worsen under the directed
edit. Preserving each stream's RMS after this edit gives +27.74. At a 5%
edit the unnormalized change is only +0.17 vs +0.26 with permutation. This
is a nonlinear sensitivity to a substantial perturbation. It coincides with
large products of late HC skip matrices. Those products omit normalization
and branch feedback, so their size alone cannot diagnose training instability.

## Many states, few leading directions in later reads

At each cut, keep the actual coefficients for the next ten reads. Track only
the direct contribution of the state at the cut, excluding new writes. Divide
each contribution by the RMS of the full pre-normalization read. Stack the
ten D-vectors per token, then measure energy explained by their first two
singular directions. This is a different matrix from the slot Gram matrix.
The higher-rank terms are assessed separately below.

| Model | First direction | First two | Rank-1 tail edit | Permuted | Rank-2 tail edit | Permuted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 100.00% | 100.00% | 0 | 0 | 0 | 0 |
| HC-4 | 84.77% | 95.28% | 2.158 | 1.680 | 0.634 | 0.620 |
| mHC-4 | 92.23% | 99.43% | 2.598 | 1.319 | 0.141 | 0.089 |
| SimpleHC-4 | 88.85% | 97.54% | 3.174 | 2.541 | 0.384 | 0.239 |
| Block AttnRes | 94.15% | 98.63% | 3.345 | 2.056 | 0.349 | 0.268 |
| VelRes-Sum | 92.09% | 98.85% | 2.804 | 3.020 | 0.283 | 0.398 |
| Signed VelRes | 95.71% | 99.55% | 1.446 | 1.074 | 0.094 | 0.078 |
| SimpleHC-2 (20K) | 90.07% | 100.00% | 1.917 | 1.214 | 0.000 | 0.000 |
| Momentum (20K) | 96.07% | 99.88% | — | — | — | — |
| VelRes-Sum (20K) | 93.38% | 98.88% | 1.368 | 0.836 | 0.030 | 0.114 |

For Standard every past term is proportional to the same residual, even though
later residuals also contain new writes. For HC and mHC, propagate past
vectors with the actual stream matrices before each next read. SimpleHC has
identity transport. For AttnRes select the original sources' current weights,
including the original portion of a source that has since grown. For VelRes
hold each new realized displacement fixed. The previous h contributes through
identity. The old velocity in group g contributes, up to a common read scale,
through

```text
mu[t,g] * RMS(h_t) / sqrt(mean(v_t^2) + tau^2) * product(beta[j,g], c <= j < t)
```

The scale ratio applies to Signed and Sum. The earlier Momentum model uses
the unnormalized read. These decompositions use the observed floating-point
gates but omit intermediate rounding. They measure the direct path and omit
information that earlier states send through new branch outputs. In particular
this is neither a Jacobian of the whole model nor the rank of the language
model. The windows have ten reads. Very distant access is outside this test.

With two scalar-mixed streams the direct old contribution lies in a
two-dimensional span, regardless of how the gates were generated. A grouped
read or retention can select different coefficients for different channel
slices. At the Sum endpoint the energy beyond rank two averages 1.147%.
Recomputing this statistic with shared retention gives 0.816%, with shared
read 0.455%, and sharing both reduces it to numerical zero. These are algebraic
changes of the recorded coefficients, with all activations held fixed. They
show an available degree of freedom. They do not measure its benefit.

The tail edit uses a clean pass to obtain a per-token best rank-r approximation.
Take the discarded contribution at each read, project it onto the tangent plane
of the current normalized branch input, subtract one quarter of it, and preserve
input RMS. Intervene at all 30 reads across the three windows together. Recompute
branch outputs and all subsequent routing on the changed trajectory. Controls
add the discarded part or permute its channels, reproject and match the tangent
norm. The bases use later layers of the clean pass and are diagnostic only.
Numerical tails below 1e-6 of total energy are ignored. The Standard outputs
and the rank-two SimpleHC-2 control stayed identical.

SimpleHC-4's effect beyond rank two exceeds its angular control by 0.145
[0.043, 0.246]. For Sum it is smaller than the control by 0.115 [0.025, 0.203].
The matched perturbation cannot show that a rank-two architecture trained
from scratch would perform identically. It does constrain the claim that
higher effective rank is the main source of Sum's performance.

## What is retained and what is adaptive?

The direct path of two-stream SimpleHC transports both states by identity. A
change to mean and difference coordinates gives an identity path for each, with
a signed difference of write gates. The normalized read also uses a relative
read coefficient. A differently named second state or signed coefficient alone
does not distinguish this mechanism from a memory.

For mHC, with the observed mixing matrices frozen, the common stream direction
has gain one. Express the product of eight consecutive matrices in an orthonormal
basis of the three zero-sum stream contrasts. Median ordered singular gains are
0.522, 0.161 and 0.005. For sixteen updates they are 0.173, 0.015 and below 0.001.
These are the ranked directions of each window. Later branches can regenerate
stream differences. SimpleHC's identity transition has unit gains in all the
contrast directions. Standard has just the common direction.

For VelRes, h is an identity path. A group of the velocity carries its old value
through the product of the corresponding retention gates. Across all eight-update
windows, the median largest / within-window median / smallest gains for Sum are
0.461 / 0.088 / 0.000003. The same summaries for Signed are 0.083 / 0.036 / 0.000032.
Products exclude later displacements and indirect feedback. The units and axes
differ from HC stream contrasts.

A cross-check selects a single best-retained group for each starting depth
using the first 64 rows. On the other 128 rows this fixed group retains 0.450
on average, compared with 0.459 for picking the best group independently for
each token. An oracle improves the coefficient by more than 0.1 in only 2.3%
of cases. At 20K the corresponding means are 0.444 and 0.459. A persistent
depth-dependent group preference is already a strong explanation for the
largest retention. This statistic alone cannot measure how useful the stored
information is.

## Testing the relative gates at fixed token mean

The read, write and retention gates have different roles. Intervene on one
family at a time after 12–15, 24–27 and 36–39 updates. For each sublayer use
an independent 64-row calibration set to estimate the mean vector of activated
gates. For every test token, find the closest vector to that template matching
the token's current mean and the activation bounds. This adds a common offset
followed by clipping, solved with bisection. It preserves group order apart
from ties. A uniform control uses that same token mean for all groups. The swap
control uses the vector at the same position in another sequence in the batch,
adjusted to the same mean.

Move the actual gate 25% toward each control. The tests have the same fractional
strength, but different absolute sizes, recorded in the CSV. Each row here is
a separate intervention. The final column is a stronger stress test replacing
the full relative profile. BPB changes are again multiplied by 1,000.

| Model | Gate | Layer template | Uniform | Other token | Full template |
| --- | --- | ---: | ---: | ---: | ---: |
| mHC-4 | read | 0.459 | 7.533 | 0.694 | 5.705 |
| mHC-4 | write | 0.681 | 26.731 | 1.275 | 14.602 |
| SimpleHC-4 | read | 0.700 | 7.634 | 0.602 | 10.401 |
| SimpleHC-4 | write | 0.337 | 4.125 | 0.502 | 4.636 |
| Block AttnRes | read | 4.962 | 69.240 | 2.083 | 17.984 |
| VelRes-Sum | read | 0.433 | 0.859 | 0.400 | 10.904 |
| VelRes-Sum | write | 0.107 | 0.596 | 0.169 | 2.017 |
| VelRes-Sum | beta | 0.441 | 0.741 | 0.249 | 17.113 |
| Signed VelRes | beta | 0.080 | 1.025 | 0.065 | 1.327 |
| SimpleHC-2 (20K) | read | 0.058 | 5.464 | 0.117 | 2.334 |
| SimpleHC-2 (20K) | write | 0.538 | 8.020 | 0.811 | 8.214 |
| Momentum (20K) | beta | 0.023 | 0.040 | 0.021 | 0.360 |
| VelRes-Sum (20K) | read | 0.227 | 0.457 | 0.322 | 5.168 |
| VelRes-Sum (20K) | write | 0.111 | 0.334 | 0.183 | 1.633 |
| VelRes-Sum (20K) | beta | 0.128 | 0.229 | 0.051 | 5.324 |

Sum relies on distinctions between channel groups in **read and retention**.
Its write is also sensitive to grouping. Fixing relative preferences at the
token's mean is less disruptive for writing. For Signed, equalizing all groups
hurts much more than keeping a fixed retention profile. Across 20K and 46,875,
Sum also shows a read effect when the relative group preference is fixed.

The separate main and replication windows use a different control, replacing
25% of the gate vector by the layer average *without* matching the mean.
For mHC the read / write / mixing changes are 0.30 / 1.17 / 2.58 and
0.32 / 1.05 / 2.56 on replication. For SimpleHC-4 the read / write changes
are 1.67 / 0.81 and 1.57 / 0.80. AttnRes has 5.26 and 5.01 for reading.
Its depth weights already sum to one. The large effect of replacing them
by uniform weights also reflects persistent preferences for specific sources.

## What remains open

The evidence separates three questions. State similarity does not reliably
diagnose waste. Direct access to a fixed segment of history is usually dominated
by one or two directions, but small components can still affect prediction.
The largest fixed-profile effect on reading among these measurements belongs
to Block AttnRes. A high sensitivity does not establish superiority or a flaw.

The clean next question is whether the major combinations of old states suffice
once a model can adapt to a constraint. A rank-constrained versus unconstrained
comparison must use the same backbone and data, and measure both natural prediction
and downstream quality. A second independent question is how much a static
relative profile plus a scalar per token recovers within each mechanism. Changing
several architectural details at once would not distinguish these questions.
No training was started here.

Existing training evidence belongs to earlier recipes. At 2K, with initial
retention 0.75, G1 Momentum scored 0.807511 BPB and G16 scored 0.804940.
With four-band initialization, G4 scored 0.806118, G16 scored 0.805479
and static G16 scored 0.808097. Signed vs fixed beta one at 8K gave
0.773270 vs 0.774415. At 20K the original periodic validations for
SimpleHC-2, Momentum and Sum were 0.751360, 0.748498 and 0.747029.
The three models differ in more than the retention gates. These data support
running a controlled comparison but cannot identify a single cause or
establish priority over prior work.

## Reproduction and scope

The 46,875-step models include released HC, mHC, Standard, SimpleHC-4 and
AttnRes and local models trained on the Dense schedule. The 20K models are
a separate comparison with SimpleHC-2. Width 1,536, 23 layers, sequence length
2,048, BF16, FA3 and seed 42. mHC uses calibrated FFN width 6,016. The rest
use 6,144. Load the exact [checkpoint manifest](../velres/2027-01-01/checkpoints.json)
with strict keys. Use the pinned NextTransformer environment at 4ebee99e,
the MemRes-D source ac338159 and the earlier Momentum source 649713d for their
respective checkpoints. No weights, optimizer states or training cursors changed.

Run on eight H100s. Use native validation packing and loss per target byte with
zero-byte targets masked. Score in 256-position head tiles. The main sample has
192 packed rows (393,216 positions) with 64 earlier calibration rows. Replication
uses 160 disjoint rows and 64 other calibration rows. The main and replication
start at packed offsets 92 and 140 per rank before calibration. Spectra and
direct transport use every 32nd position of the main sample, 12,288 token
positions. Transport uses all contiguous windows within the first 45 writes.
The tail edits use 128 other rows at offset 200, and mean-preserving gate
controls use 64 calibration and 192 test rows beginning at offset 224. The
pilot is excluded. Paired intervals use 4,000 bootstrap resamples of whole
rows, conditional on one training seed, and are exploratory.

Unmodified replay matched sampled inputs of every branch and final hidden
states on the first batch of each checkpoint. At the single cuts we verified
that the initial read remained identical on sampled positions. Self-substitution
of the velocity read coefficient returned the original hidden state.
Norm-preserving edits rescale each carrier individually after the partial
projection. Delta changes both the complement projection and correction.
Chord stores two tangent-related states, and its whole-candidate projection
sensitivity also reflects its own geometry. The contrasts are observational across architectures. Full compression is a distribution
shift. None of these interventions is a substitute for a retrained model.
