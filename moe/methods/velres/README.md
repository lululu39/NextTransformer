# VelRes

[Run and checks](../../../docs/runs/2026-12-26-moe-velres.md) · [Config](../../configs/d1024-240tpp/velres.json) · [Cost](../../evidence/costs/d1024-240tpp/velres.json) · [Tests](../../../tests/test_moe_velres.py)

Each token carries two vectors, a position h and a velocity v. For each attention and FFN, predict a signed read coefficient from h, then use the existing MoE normalization and gate on the mixed input.

```text
μ = 2 tanh(z(h) / 2)
mix = unit_rms(h) + μ v / sqrt(mean(v²) + 0.05²)
input = GatedNorm(RMSNorm(mix))
U = s_parallel F_parallel + s_perp F_perp
h_next = h + U
v_next[g] = β[g] v[g] + η U[g]
```

Here F is the raw sublayer output, decomposed along v. Both directional gains start near 0.05 and are bounded by 2. The 16 retention gates start in four bands near 0.2, 0.4, 0.6 and 0.8. Each gate sees all channels. The last FFN writes only the position and the prediction head applies the same read rule to that new position and incoming velocity.
