# Where VelRes-Sum writes overlap retained velocity

The [VelRes-Sum run](2026-12-31-velres-simple-g16-alpha-sum.md) (`4dea6de6`) has a concentrated
direction in its late residual layers. A single correction coefficient can conceal opposing
local projections. The difference is strongly concentrated in one group and in components
shared across tokens. These observations motivate local control over repeated writes.
Neither wasted capacity nor a downstream benefit follows from the projection alone.

## Read-only protocol

Use the runs' frozen source trees, model configurations and dependency locks. VelRes-Sum
uses revision `4ebee99e86bcb7fe80a04e68f2d371bef2ebc9bb`. The [Group Delta trial](2027-01-01-velres-sum-group-delta.md)
(`d8999e83`) uses `edb5c74d96a617a51225a85f3d899566c0540bee`. Both use seed 42, the same
validation stream and tokenizer, 23 layers, width 1,536, BF16, FA3 and eight H100s. No
parameter updates or changes to training state occurred in these diagnostics.

Screen the first two batches of eight 2,048-token sequences per rank on Sum at 5K, 15K,
25K, 35K, 40K and 46,875. Use the next batch of 64 sequences for replication and
controls at 5K, 25K, 40K and the endpoint, plus the paired 5K Delta comparison.
There are 261,867 and 130,938 non-BOS tokens in the two samples. Omit the first
attention write because the incoming memory is identically zero. Layer and group
numbers below start at one, channel indices at zero. This is one training seed.

At each write, take the actual retained state p, scaled displacement u and momentum
write w. Evaluate both correction rules at those same states, preserving the G16
write gates, including for the global coefficient. This isolates coefficient scope.
The earlier trained Global Delta also changed the write gate to a scalar.

```text
p_g = beta_g v_g            u_g = alpha F(q)_g             w_g = eta_g u_g
r_g = dot(p_g, u_g) / (dot(u_g, u_g) + 1e-6)
R   = dot(p, u) / (dot(u, u) + 1e-6)
local write = (1 - r_g) w_g       global write = (1 - R) w_g
```

The target projection coefficient of one is a modeling choice. Calling r above
one an overshoot is relative to that target. Momentum may use aligned accumulation
to amplify useful features. For each token and write, define the energy share as
the squared norm of w in a group divided by the sum across groups. Count a strong
conflict if groups above r = 1.1 and groups below r = 0.9 each account for at least
10% of that energy. This exploratory threshold excludes near-ties and small writes.
The continuous alternative measures the energy share where local and global write
signs disagree, with the boundary at one. Average each metric equally over tokens
and the 45 analyzed sublayers unless indicated otherwise.

## Evidence on unseen sequences of the original model

| Step | Conflict | Random groups | Excluding group 3 | Centered vectors | Layers 19–21 only | Sign disagreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5K | 13.37% | 14.41% | 2.11% | 2.43% | 74.33% | 5.38% |
| 25K | 10.42% | 8.16% | 1.06% | 1.75% | 63.64% | 3.80% |
| 40K | 11.20% | 7.19% | 0.96% | 1.84% | 65.14% | 3.62% |
| 46,875 | 11.07% | 6.94% | 0.99% | 1.82% | 68.82% | 3.70% |

Random groups average four fixed permutations of 1,536 channels into groups of 96
(generator seed 20270101). Keep all original gates associated with their channels.
Center p and u separately using per-sublayer means from the screening sample. The
controls modify statistics only. The native partition has more conflicts than
the random partitions at the endpoint, though the ordering reverses at 5K.

At the endpoint, group 3 in layer 20's FFN would reverse direction on 90.41% of
tokens, compared with 0.68% globally. On 89.74% of tokens group 3 would reverse
while the global rule still writes forward. The observed group mean retention is
0.9985 and its mean write gate is 0.5826. The native rule can retain and add to
this direction simultaneously.

Pooling squared write energy across tokens and layers gives a different denominator.
Only 3.11% of that energy has opposite signs under the two rules. Group 3 accounts
for 90.96% of the disagreement energy and 45.00% of all write energy. Layers 19–21
account for 76.16% of disagreement energy. Channel 284 in group 3 alone contains
24.07% of retained energy in the screening sample, and its per-site mean explains
91.26% of that channel's energy. Removing the largest retained-energy channel at
each site drops conflict to 7.36%. Removing eight drops it to 3.04%.

As a diagnostic only, give group 3 one coefficient and pool the other 15 for a
second coefficient. Average sign disagreement with the full local rule falls
from 3.70% to 0.32%. The index was selected on this run and should not be hardcoded.
The data motivate testing more than one correction coefficient. They do not
establish 16 as optimal.

## Direct 5K comparison

Both runs started from identical initialized parameters, with the same data and
schedule. The single architecture change is the memory write rule. The differences
below include adaptation of the gates and branch representations.

| Quantity | VelRes-Sum | Group Delta |
| --- | ---: | ---: |
| Official periodic validation BPB | 0.780598 | 0.781154 |
| Strong conflict | 13.369% | 0.020% |
| Strong conflict in layers 19–21 | 74.33% | 0.13% |
| Mean sign disagreement | 5.38% | 0.009% |
| Mean learned write gate | 0.507 | 0.303 |
| Mean learned retention | 0.677 | 0.672 |
| Mean squared cosine of updated h and v | 0.473 | 0.446 |
| Mean largest channel share of updated velocity | 10.29% | 7.62% |
| Last FFN largest channel share only | 95.96% | 97.85% |

In the trained Delta model 35.59% of nominal write energy has 0.1 < r <= 1 and
only 0.009% has r > 1. These fractions use within-token energy shares averaged
over sites. The observed behavior is chiefly attenuation. The final FFN is a
counterexample to blanket claims about concentration. Pooling energy over all
sites would assign it 91.86% of the total for Delta in the screening sample.
For the measured writes, FP32 reconstructions before BF16 rounding agree with
the actual stored states to relative L2 error below 0.18% per site.

## Check against local loss gradients

At the four Sum checkpoints, differentiate held-out next-token losses with
respect to states only. For each sequence, sum the contributions over non-BOS
input positions and sites, and divide by scored bytes times ln(2). Zero-byte
targets contribute no loss. The direction for an infinitesimal interpolation
toward a local Delta write is -r_g w_g. Use -R w_g for global, and subtract
the projection of u onto h + u before applying eta for the complement control.
Gradients include all downstream reads. The replay matched the original states,
queries, gates and per-token losses. These are first-order frozen-weight
diagnostics, not retraining results.

Positive values indicate a predicted BPB decrease per unit of interpolation
near zero, averaged across 64 sequences. Approximate 95% intervals use the
paired standard error across sequences. They omit seed variation.

| Sum step | Global | Local | Local minus global, 95% interval |
| --- | ---: | ---: | ---: |
| 5K | +0.000589 | +0.000743 | +0.000154 [−0.001076, +0.001384] |
| 25K | −0.000260 | +0.000545 | +0.000805 [−0.000055, +0.001666] |
| 40K | −0.000150 | −0.001387 | −0.001237 [−0.002156, −0.000319] |
| 46,875 | −0.000076 | −0.000765 | −0.000690 [−0.001660, +0.000281] |

The held-out gradients give no consistent preference for stronger local erasure.
A separate one-write calculation on the screening sample at the endpoint puts
mean squared h-v cosine at 0.379 for the observed update, 0.379 for local Delta,
0.382 for global Delta and 0.242 for the complement control. This last operation
directly targets h-v overlap. Delta addresses repeated displacement directions,
which is a different objective.
