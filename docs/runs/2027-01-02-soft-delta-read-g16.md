# Soft Delta Read with G16 input memory

[Run a5d00db4](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/a5d00db4) ·
[Source revision](https://github.com/lululu39/NextTransformer/tree/879038e24b4c89e3ba6c911bbcb993f7a4d89062) ·
[Preset](../../configs/residual/soft_delta_read_g16.json) ·
[Plugin](../../nexttransformer/methods/soft_delta_read_g16/) ·
[Shared kernels](../../nexttransformer/methods/delta_read_g16/kernels.py)

One new seed-42 formal Dense run from scratch. The preceding [hard Delta Read
run](2027-01-01-delta-read-g16.md) was stopped at user request. Its last
logged train step was 1,480 and its last complete checkpoint was 1,000.

## Architecture

All 46 sublayers use the parent memory-of-inputs recurrence and the same gate
input, a sum of normalized position and soft-normalized memory (tau 0.05). The
full-width projection generates 49 logits, with four independent family scales.
At a nonzero group the projected component is the ordinary Euclidean projection
of h onto the incoming m. A zero group has zero projection.

```text
beta   = sigmoid(z[0:16])
eta    = sigmoid(z[16:32])
lambda = beta * sigmoid(z[32:48])
alpha  = 2 * sigmoid(z[48])
q      = RMSNorm(h - lambda * proj_m(h))
h_next = h + alpha * F(q)
m_next = beta * m + eta * q
```

All 16 projections operate over groups of 96 channels in FP32, then normalize
over 1,536 channels. The zero initial memory and independent final signed G16
read of both updated states are unchanged. Guard the sigmoid endpoints against
FP32 underflow or rounding to one. The analytic backward adds the read
contribution into the beta derivative and propagates the memory-write gradient
into the previous q. The formal cost proof is +0.5775% vs the Dense anchor,
1,359,299,743 parameters, and FFN 6,144.

The new lambda rows and biases start at zero. All family scales start at
0.01. Initial beta and eta are 0.5, lambda is 0.25 and alpha is 0.05.
As requested all output projections, including the first attention output,
use the native zero initialization, matching [VelRes-Sum](2026-12-31-velres-simple-g16-alpha-sum.md).
Consequently a comparison with hard Delta Read changes both the read
coefficient and initialization of this one matrix.

## Verification

- Eight H100s, BF16, FA3. Verified all initial parameters against Sum, auxiliary
  grouping, formal admission, the 22 capped CORE tasks, and a sharded FSDP
  backward after CORE with finite gradients. The isolated read test passes
  gradients to both the beta and lambda projections.
- [FP64 reference checks](../velres/2027-01-02/soft-delta-kernel.csv)
  include BF16 rounding at state boundaries. Worst relative L2 errors were
  0.000043 forward and 0.00300 backward. The minimum backward cosine was
  0.9999955. Reran the hard boundary checks.
- [First full batch](../velres/2027-01-02/soft-delta-step0.csv) used
  1,048,576 training positions on a separate cursor. The minimum projected
  RMS was 0.74950. All 46 branch output matrices had finite nonzero gradients.
  Global gradient norms were 0.407979 for both Soft and Sum.
- Same-machine DDP timing, medians after three warmup steps in nine synthetic
  updates per method. Soft measured 1.8620 s/step, 563.1K tokens/s, 33.45%
  theoretical MFU, with 38.89 GiB peak allocated after warmup. Sum measured
  1.8267 s/step, 574.0K tokens/s and 34.09% MFU with the same peak.
- The trainer inherited the locked dependencies, ClimbMix order, seed,
  tokenizer, 2,048 context, 8 × 8 rows per microstep, eight accumulation rounds,
  optimizer, original 40-step LR warmup and 46,875-step schedule. It uses no
  offload or wall-time limit. Keep the original evaluation and rolling saves.

## Scheduled measurements

At every scheduled validation record actual lambda histograms per site and
group, plus the original beta, eta, alpha and signed readout instrumentation.
At updates 500, 1,000 and 2,000, [the diagnostic](../../launch/delta_read_lags.py)
samples 24 packed rows per rank starting at zero-based row 100, taking
positions 31, 63, ... per row. It uses exactly the 12,288 positions of the
previous input probes. Record mean cosine and mean absolute cosine for each
lag over the actual 46 branch inputs. The lag is measured in sublayers.
Use the full periodic 41,943,040-token validation BPB for comparisons.

The signed cosine and BPB panel names in W&B are input_cosine/soft_lag1
(and lag2, lag4, lag8) and comparison/soft_bpb. At each milestone the training
directory also receives input_cosine/step_NNNNNNNN.json. The separate local
monitor checks the dimensions, values and gate records against the official
validation and writes a comparison CSV. The bounded logging test exercised
the 192-row sample without advancing the training stream.

| Step | Reference | BPB | Lag 1 | Lag 2 | Lag 4 | Lag 8 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 500 | Hard | 0.905678 | −0.43368 | 0.84792 | 0.85316 | 0.75706 |
| 500 | Sum | 0.893193 | — | — | — | — |
| 1,000 | Hard | 0.847703 | −0.44213 | 0.84100 | 0.83646 | 0.73474 |
| 1,000 | Sum | 0.836738 | — | — | — | — |
| 2,000 | Sum | 0.804199 | 0.87283 | 0.89408 | 0.84892 | 0.77768 |

The 500 and 1,000 Sum checkpoints were pruned. Hard never reached 2,000.
No neighboring steps were substituted. This is a launch record.
