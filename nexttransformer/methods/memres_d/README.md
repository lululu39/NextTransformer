# MemRes-D

For new full-channel SingleNorm G16 runs use [memres_d](../../../configs/residual/memres_d.json) for initial retention 0.5 or [memres_d_beta75](../../../configs/residual/memres_d_beta75.json) for 0.75. All 16 retention gates remain independently trainable.

The embedding path normalizes each token before smear. The smear output directly initializes the residual position, with zero memory. The lookahead and the input to the control projection retain their own normalization.

```text
h₀ = Smear(RMSNorm(Embedding(tokens)))
m₀ = zeros_like(h₀)
q  = RMSNorm(h + μm)
```

Both variants reuse the original SingleNorm read and Delta write kernels. The attention and MLP outputs go directly into the position update. The last FFN only updates the position.

Keep the original method IDs for checkpoints trained with the additional normalization after smear. The [0.5 control](../../../configs/residual/chordres_flat_group16_single_norm.json) and [0.75 control](../../../configs/residual/chordres_flat_single_norm_beta75.json) have the same parameter layouts as the new versions, but their initial residual states differ.

[Initialization and gradient tests](../../../tests/test_memres_d.py) · [Cost audit](../../../evidence/costs/memres-d/summary.json)
