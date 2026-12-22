# Group16 Delta with the full displacement

[Plugin](https://github.com/lululu39/NextTransformer/tree/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_delta_group16_raw) · [Reference](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement_delta/__init__.py) · [Triton](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/nexttransformer/methods/chordres_flat_complement_delta/kernels.py) · [Tests](https://github.com/lululu39/NextTransformer/blob/57d999480da568d36ab0dfd81a304711c63bcbd2/tests/test_chordres_flat_delta_gates.py) · [Cost](../../evidence/costs/chord-flat-group16-raw-step/chordres_flat_delta_group16_raw.json)

## Paired comparison

Does removing the component of the displacement parallel to the new position help the memory update? For a matched input, both models compute the same Soft Force, step U and x = h + U. They differ only in the observation supplied to the full-width Delta update.

    Original Group16      u = U − proj_x(U)
    Group16-Raw           u = U

    b_g = β_g m_g
    k = u / ‖u‖
    v = ‖u‖
    m_next = b + η (v − dot(k,b)) k

A nonzero collinear step now yields a valid observation. For U = 0 the memory retains only b. The implementation uses the FP32 step before rounding x. It keeps the 16 full-input retention gates, one global correction, zero initial memory, two position gains, lookahead and terminal position-only write. The [original Group16 run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/31be0805) reached validation BPB 0.808046 at step 2,000.

## Verification and queue

The kernel passed the collinear and zero-step cases on eight H100s. Against the independent normalized-key FP64 oracle, the maximum relative L2 error across sampled forward and backward tensors at width 1,536 was below 0.00169 and the minimum cosine exceeded 0.9999985. The shared kernel's projected mode matched the archived Group16 forward and backward bitwise. Both variants matched on position outputs for paired inputs, initial weights and initial logits. A variable-length CORE-22 check capped at 32 examples per task was followed by a synthetic FSDP forward and backward at 256 tokens per rank. All 395 trainable tensors received finite gradients.

Queued at 13:53 Beijing time on 21 December 2026 after [Complement-Group16](2026-12-21-complement-group16.md). A three-step real-data check precedes the fresh run `dense-Flat-Delta-Group16-Raw-2k-seed42` at [b69649e](https://github.com/lululu39/NextTransformer/tree/b69649e8b580d7d2ba07145f9775710da33c913c). Both variants have 1,357,198,616 parameters. The unprojected variant costs 0.3423% above the Dense FLOPs anchor.

The ClimbMix order, tokenizer, uv.lock, 23-layer backbone, FFN 6,144, native optimizer and 46,875-step LR schedule match Group16. Seed 42, BF16, eight H100s and eight microbatches of eight sequences per rank at context 2,048 give 1,048,576 tokens per update. Validate BPB every 250 updates and save a resumable checkpoint at step 2,000. The first full CORE evaluation occurs at 8K.
