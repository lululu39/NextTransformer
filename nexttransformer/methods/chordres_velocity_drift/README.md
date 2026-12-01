# Direct velocity drift in the Chord position update

Start each token from zero velocity. Each attention and MLP sublayer adds one independent signed scalar ρ, initialized at zero and trained in the same auxiliary AdamW group as the other Chord controls. For the 23-block shell this adds 46 parameters. The first sublayer receives identically zero velocity, so its ρ has zero gradient.

The position update uses the incoming velocity before retraction to the unit-RMS sphere.

```text
delta = F / sqrt(mean(F²) + 0.05²)
h_next = unit_rms(h + alpha_parallel * delta_parallel + alpha_perp * delta_perp + rho * v)
```

The learned lookahead μ still controls the branch input. Velocity retains the parent rule, including the write from the actual displacement h_next − h and projection onto the tangent plane at h_next. The fused BF16 Triton write loads ρ inside the position update and differentiates through both returned states. The scalar gradient reduces one FP32 dot product per token. Training uses the parent fused read and preserves its native attention value embeddings.

The screen launcher runs 2,000 updates on the original 46,875-update schedule. On rank zero, the first validation minibatch supplies each site's ρ and RMS(ρv) / RMS(h_next − h) over every 32nd token. A zero denominator is reported as zero. The ratio compares magnitudes and need not be below one. [Matched control](../chordres_update_soft_force/README.md)
