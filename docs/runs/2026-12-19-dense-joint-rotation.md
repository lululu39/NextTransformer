# Joint Rotation Residual in Dense

[Joint Rotation](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/nexttransformer/methods/joint_rotation/__init__.py) carries a position and a velocity per token. Each attention and FFN site has its own projection W, bias and scale. The scalar angle depends on the incoming position only.

    v0 = 0
    theta = bias + scale * W RMSNorm(h)
    corrected = v + Branch(RMSNorm(h))
    h_next = cos(theta) h + sin(theta) corrected
    v_next = cos(theta) corrected - sin(theta) h

The rotation preserves the joint squared norm of h and the corrected velocity in exact arithmetic. Adding the branch output can change this norm. The last FFN only returns h_next. The angle projection and rotation use FP32 arithmetic with BF16 state boundaries. The [Triton kernel](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/nexttransformer/methods/joint_rotation/kernels.py) fuses the angle, velocity addition, rotation and next read, and recomputes the intermediates for backward. Both inputs to the velocity addition receive the same adjoint.

## Initialization and verification

Each W starts at zero. Each scale starts at 0.01 and each bias at 0.01 radians. At initialization the native attention output and MLP down projections are zero. A zero angle everywhere would block branch gradients. With 46 turns of 0.01 radians the ideal final position is cos(0.46) times the initial position. The measured BF16 RMS ratio was 0.9074 on a 128-token input, compared with 0.8961 in exact arithmetic. The [configuration](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/configs/residual/joint_rotation.json) adds 70,748 auxiliary AdamW parameters with peak LR 0.000848528137423857 and zero weight decay.

- The [fixed-shape check](../../evidence/costs/joint-rotation/joint_rotation.json) counted 1,355,881,316 parameters and 4,676,682,225 training FLOPs per token, 0.0917% above the Dense SSSL anchor. The source fingerprint passed.
- The [tests](https://github.com/lululu39/NextTransformer/blob/8659882dce9f1e296f8e328167523a7d51bf8d4b/tests/test_joint_rotation.py) cover zero outputs, dynamic angles, terminal and internal sites, noncontiguous inputs and a three-block recurrence. Across eight H100s, vector gradients at width 1,536 had cosine above 0.99999999 against an FP64 oracle with the same BF16 boundaries.
- All 169 shared parameter tensors matched Standard Residual bitwise at seed 42. The capped CORE-22 scorer covered up to 32 examples per task at context 2,048. An eight-way FSDP forward and backward with 256 synthetic tokens per rank produced finite gradients for all 304 trainable tensors. All 46 branch output projections had nonzero gradients.
- A transition on 8 × 2,048 × 1,536 activations took 105 µs forward and 303 µs forward plus backward, including the projection adjoint. The corresponding unfused Torch times were 3,775 µs and 8,650 µs. These are medians across eight rank medians of 31 CUDA Graph replays on shared GPUs, excluding attention, FFN and the small weight scaling operation.

## Dense 8K launch

[Joint Rotation 8K](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/7ca8187d) started on 19 December 2026 at 19:01 Beijing time from [9f71410](https://github.com/lululu39/NextTransformer/tree/9f71410fa6d2b207012d117c310d67c551a7aa2a) and its uv.lock. The model configuration changes only the method relative to [Rotational Memory](2026-12-19-dense-rotational-memory.md). The training and evaluation settings, ClimbMix manifest and tokenizer match the preceding run.

The separate three-update real-data check ran with tracking disabled. Loss decreased from 10.397691 to 10.240868. Updates two and three averaged 546K tokens/s across eight H100s. Peak allocated memory reached 48.93 GiB. All 46 projection weights, scales and biases changed from their initial values. The tracked run then started from scratch with seed 42.

Each GPU accumulates eight microbatches of eight 2,048-token sequences in BF16. The native 46,875-step Muon and AdamW schedule retains 40 warmup steps. Validation runs every 250 updates. Two rolling checkpoints are kept at a 500-step interval. The segment ends after the 8,000-step validation, full CORE-22 and resumable checkpoint at 8,388,608,000 tokens.

The user stopped this run at 19:19 Beijing time on 19 December 2026 to run [Ambient Chord with fixed zero initial velocity](2026-12-19-dense-ambient-zero.md). The last training log was at step 510. Step 500 validation BPB was 0.930007. This segment ended before its first full CORE evaluation.
