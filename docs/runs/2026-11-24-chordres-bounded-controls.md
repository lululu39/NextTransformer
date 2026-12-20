# Joint-RMS ChordRes with bounded token controls

This fresh 8,000-update comparison inherits the [unbounded joint-RMS run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/9fda8c33). Its gradient norm rose from 2.10 at update 100 to 842 at 130 and 6.38e9 at 170. Use the bounded lookahead, position gains, retention and displacement-to-velocity gains described in the [method](https://github.com/lululu39/NextTransformer/tree/85e2166721afe4177bda915368d725830c47de18/nexttransformer/methods/chordres_joint_gate_bounded). Both h and v still condition the gate. The effective initialization is preserved, with the raw alpha and gamma biases translated into the new parameterization.

Train the 23-layer, width-1,536, FFN-6,144 model with 12 attention value embeddings, input smear, zero initial velocity, ordinary LM head, normal seed-43 output projections, seed 42 and saved BF16 forces. Keep the high control-group AdamW peak LR of 0.0024494897427831783. Use eight GPUs, B8 and eight accumulation steps, 2,048-token context, the identical ClimbMix stream and 46,875-update schedule, and a target of 8,000 updates. Validation BPB runs every 250 updates, with CORE-22 at 8,000.

The [gradient stop](../../launch/chord_gradient_stop.py) records the global gradient norm each update. Two consecutive norms at or above 10,000, or a nonfinite norm, stop the job before the next parameter update. The failing model state and the final rank-zero microbatch are saved for read-only diagnosis. No gradient clipping or automatic replay is added.

The fixed-shape audit measured 4.690243 GFLOPs per input token (0.382% above the reference anchor), with 1,356,649,497 parameters. On all eight training GPUs, both regular and terminal fused sites matched the independent eager reference for outputs and gradients at moderate and saturating gate values. The full-batch run was submitted to the eight-GPU queue using source revision `c31127b4f8a24b6d0858a3ddc20bb27724088068`. The intended W&B run name is `chordres-joint-rms-bounded-mu3-alpha1-beta1-gamma2-highlr-8k-seed42`.

The first full-model preflight identified a 2.61e-8 FP32 difference between the old softplus and new sigmoid at initialization. The bounded position sigmoid is evaluated in centered odds form around the old FP32 step (0.049999985843896866), preserving its mathematical upper bound of 1. The updated cost is 4.690244 GFLOPs/token.

[Online training](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/f0d32bb6) started from scratch at source revision `a17bc3f`. Both eight-rank updates passed, all 1,356,649,497 parameters matched in shape, the initial logits were identical on the verification sequence, and initial cross entropy was 10.39548248. The eight-card reservation was handed to the training ranks with 60 GiB per card.

## Through 250 updates

| Update | Bounded gradient norm | Unbounded joint gradient norm | Bounded training CE |
| ---: | ---: | ---: | ---: |
| 100 | 0.416447 | 2.09863 | 3.981236 |
| 130 | 0.304481 | 842.17 | 3.675997 |
| 170 | 0.528324 | 6.38223e+09 | 3.478612 |
| 250 | 0.630145 | 1.52989e+13 | 3.299800 |

At 250 updates, validation BPB was 1.001307 for the bounded model, 1.137413 for the unbounded joint gate and 1.011102 for the static Chord control. The maximum global gradient norm over **every** update from 120 through 250 was 0.96338. The 8,000-update experiment continued past this check.
