# Single-stream Dual G16 with a scalar step and a grouped read

[Model](../../nexttransformer/methods/single_stream_g16_dual_step_read/__init__.py) ·
[Triton kernels](../../nexttransformer/methods/single_stream_g16_dual_step_read/kernels.py) ·
[Preset](../../configs/residual/single_stream_g16_dual_step_read.json) ·
[Cost audit](../../evidence/costs/single-stream-g16-dual-step-read-8k-20261228/single_stream_g16_dual_step_read.json)

Parent is [Dual G16 with a scalar step](2026-12-28-single-stream-g16-dual-step.md)
(run `7909d5a4`, revision `688b72e`). Each of the 46 attention and MLP
sublayers performs one pre-norm and one full-width gate projection.

```text
x = RMSNorm(h)
z = W x
beta  = sigmoid(z[0:16] + b[0:16])
eta   = 2 sigmoid(z[16:32] + b[16:32])
mu    = 2 sigmoid(z[32:48] + b[32:48])
alpha = 2 sigmoid(s z[48] + b[48])
q = mu * x
u = alpha * F(q)
h_next = beta * h + eta * u
```

Each group covers 96 consecutive channels. The branch consumes q directly,
including its learned amplitude. The skip path retains the raw position h.
The final LM head and its native normalization remain unchanged.

All 49 projection rows start at zero. The initial values of beta, eta, mu
and alpha are 0.99, 1, 1 and 0.05, respectively. Only the scalar alpha row
has a modulation scale, initialized to 0.01. The 16 new mu rows add
1,131,232 parameters. The gate parameters stay in the auxiliary AdamW
group. The model has 1,359,275,012 parameters, FFN width 6,144, 23 layers
and 0.5115% training FLOPs above the Dense anchor.

The fused gate projection applies the biases and gate nonlinearities
before storing the controls. Its backward combines the direct mu times
branch gradient with the gradient through all 49 logits. The grouped
write and its backward operate in FP32 at the BF16 state boundaries.
[Tests](../../tests/test_single_stream_g16_dual_step_read.py) check the
identity initialization, nonuniform reads without renormalization, and
forward and backward against an independent FP64 calculation.

Run `dense-single-stream-g16-dual-step-read-8k-seed42` from scratch
after the parent saves step 1,000. Use the first 8,000 updates of the
same 46,875-step schedule with seed 42, eight H100s, BF16, FA3, ClimbMix,
context 2,048 and global batch 1,048,576 tokens. Keep the dependency lock
and reference evaluation protocol. Use the [gate logging entry point](../../launch/train_single_stream_forgetting.py)
for per-sublayer and per-group histograms. The 736 mu gates use [0, 2]
bins. Record BPB every 250 steps, retain 2K and 8K checkpoints and
evaluate full CORE-22 at 8K. Compare to the parent through 1K.
