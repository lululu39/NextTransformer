# Single-stream G16 read and write kernels

This report uses the defaults at revision `86ff4e8`. New runs use the
[fused direct BF16 path](2026-12-29-g16-boundary.md).

[Implementation](../../nexttransformer/methods/single_stream_g16_dual_step_read/) ·
[Tests](../../tests/test_single_stream_g16_dual_step_read.py) ·
[Measured steps and parity summary](artifacts/g16-read-kernel-comparison-20261229.json)

The [original 8K run](2026-12-28-single-stream-g16-dual-step-read.md)
used revision `a6acc9e`. This benchmark loads that checkpoint with the same
parameter names and shapes. No pretraining was launched for the benchmark.

## What backward saves

One stream describes what crosses a sublayer boundary. Autograd also needs
the branch inputs and outputs to train the gates. At 16,384 tokens per rank
and width 1,536 a BF16 activation takes 48 MiB. Keeping one additional
activation for all 46 sublayers costs 2.156 GiB per GPU.

* The G16 write also prepares the next pre-norm. It rounds the updated h
  to BF16 before the RMS reduction, preserving the native rounding order.
  Backward recovers x from h and a per-token inverse RMS. The first site
  keeps its own pre-norm. The last site leaves the final norm to the head.
* The attention and MLP input q is recovered once per branch backward.
  Its Q, K, V and value-gate views use the same reconstruction.
* The MLP regenerates its squared ReLU alongside the activation derivative.
  The output weight gradient uses this temporary. This saves one width-6,144
  tensor per layer. The same optimization can be used by other methods.
* The selected path keeps the raw branch output F. Replaying it costs at
  least another output projection. The gate derivatives require F in both
  single-stream G16 and two-stream Simple VelRes.

## Projection choice

The default gate projection keeps the existing IEEE FP32 accumulation.
The tensor-core option decomposes FP32 values into BF16 components,
accumulates the dot products in FP32 and uses a smaller split reduction
for the weight gradient. Its reduction order changes rounding. To opt in,
call the following on the unwrapped model before distributed wrapping.

```python
model.use_tensor_core_gates(True)
```

The setting is per model and has no state-dict entries. Record it explicitly
for any new experiment. Keep existing training resumes on their pinned source.

## Measured throughput and memory

The in-memory benchmark used eight H100 80GB GPUs, BF16, FA3, the native DDP
wrapper, eight accumulation rounds, microbatch eight, context 2,048, native
optimizer and 1,048,576 input tokens per update. Synthetic inputs used a
fixed generator per rank. Timings include forward, backward, gradient
synchronization and optimizer updates. Data loading, evaluation, saving
and W&B are excluded. No CPU offload or changes to the model width, loss,
optimizer or batch size were used.

| Method | Tokens/s | MFU | Peak GiB/GPU |
| --- | ---: | ---: | ---: |
| Parent without mu | 491,362 | 29.12% | 46.94 |
| Parent without mu, same MLP optimization | 515,111 | 30.53% | 42.62 |
| Original G16 read | 489,636 | 29.06% | 49.13 |
| Optimized G16, default FP32 | 522,024 | 30.99% | 40.56 |
| Optimized G16, tensor cores | 554,081 | 32.89% | 40.56 |
| Simple VelRes + alpha | 517,617 | 30.74% | 49.35 |
| Simple VelRes + alpha, same MLP optimization | 543,442 | 32.27% | 45.03 |
| Two-stream SimpleHC Fast | 540,863 | 32.00% | 45.74 |
| Two-stream SimpleHC Fast, same MLP optimization | 567,734 | 33.59% | 41.43 |

Throughput uses the median update duration across ranks and then across
timed updates. The two optimized and two parent rows use seven measured
steps after four warmup steps. The other comparison rows use six after three warmup steps.
Memory is the maximum allocated memory across ranks in the measured window.
For the original G16 baseline the recorded peak is from the final measured
step. Controls with the same MLP implementation used a benchmark-local
substitution, leaving their repository implementations unchanged.

With the original kernels, adding mu reduced measured throughput by 0.35%
and raised peak allocated memory by 2.19 GiB. The branch input no longer
shared storage with x. The optimized paths rebuild those views in backward.

The full tensor-core version saves 8.58 GiB per GPU and increases
throughput by 13.2% over the original. Against the two-stream controls with
the same MLP optimization it is 2.0% faster than Simple VelRes + alpha and
2.4% slower than SimpleHC Fast. These are short synthetic measurements.

In an earlier tensor-core prototype with the same reconstruction policy,
keeping F gave 551.7k tokens/s at 40.56 GiB. Replaying attention output
projections gave 544.7k at 39.48 GiB. Replaying both attention and MLP
output projections gave 516.4k at 38.40 GiB. These exploratory cases use
four timed updates and the last update's peak. Only the F-retaining path
is used in the plugin.

## Numerical checks

On the frozen 8K checkpoint, random token inputs of lengths 257 and 2,048
were compared with the original implementation on all eight ranks.
The default path matched hidden states, logits and loss exactly on the
tested inputs. The tensor-core path uses a different reduction order.
The table gives the largest absolute CE difference and smallest cosine
across eight ranks. Gradient cosine uses the concatenation of all parameter
gradients per rank. The old-versus-old repeat measures run-to-run variation.

| Projection | Tokens/rank | Max absolute CE change | Logit cosine | Gradient cosine |
| --- | ---: | ---: | ---: | ---: |
| Original repeated | 257 | 0.0000000 | 1.000000000 | 1.000000000 |
| Default FP32 | 257 | 0.0000000 | 1.000000000 | 1.000000000 |
| Tensor cores | 257 | 0.0096169 | 0.999912168 | 0.999873055 |
| Original repeated | 2,048 | 0.0000000 | 1.000000000 | 0.999999145 |
| Default FP32 | 2,048 | 0.0000000 | 1.000000000 | 0.999999069 |
| Tensor cores | 2,048 | 0.0045500 | 0.999925661 | 0.999991246 |

Separate kernel checks used 257 and 16,384 rows per GPU with zero and
nonzero gates. Both projections met the existing FP64 thresholds. The
largest relative L2 error for the tensor-core gate values was below
6e-8 after accumulating low-order corrections within each tile. Fused
pre-norm outputs and derivatives, regenerated reads including strided
views, and squared-projection forward and backward matched their separate
operations bit for bit on the tested inputs. A capped evaluation covered
all 22 CORE tasks, followed by eight-rank FSDP backward checks with both
projection choices. The tests assess numerical agreement and execution.
A training run would be needed to measure convergence.
