# Flat and Chord research

Use [VelRes (four-band G16)](../memres_g16_momentum/README.md) for new Dense memory experiments. These three comparison baselines share the same backbone, Soft Force and fixed zero initial velocity. Each carries two D-dimensional vectors per token.

| Method | Configuration | Implementation | Run |
|---|---|---|---|
| Flat | [chordres_flat](../../../configs/residual/chordres_flat.json) | [Reference](./__init__.py) · [Triton](./kernels.py) | [e3cd477b](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e3cd477b) |
| Chord | [chordres_update_soft_force](../../../configs/residual/chordres_update_soft_force.json) | [Spherical position and tangent velocity](../chordres_update_soft_force/) | [61fdbef5](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5) |
| MH-Chord | [chordres_channel_groups4_beta_ladder](../../../configs/residual/chordres_channel_groups4_beta_ladder.json) | [Four heads with group-local reads](../chordres_channel_groups4_beta_ladder/) | [58c270d6](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/58c270d6) |

The [fixed-recursive Dense and MoE ports](../../../docs/runs/2026-12-05-chord-ports.md) of Chord and MH-Chord remain available.

## Flat update

Each attention or FFN reads its own six token-dependent controls from h. Split the normalized branch output f and the position update U along the incoming memory v. With zero v, both parallel components are zero.

```text
q = RMSNorm(h + μv)
z = Branch(q)
f = z / sqrt(mean(z²) + 0.05²)
U = α∥ f∥ + α⊥ f⊥
h′ = h + U
v′ = βv + γ∥ U∥ + γ⊥ U⊥
```

Only the branch input is normalized at read time. After initialization, both stored states have unconstrained norms. The last FFN only writes h. For memory comparisons, keep the position update and read fixed and change the final line.

## Archived memory experiments

The [December 22 archive](https://github.com/lululu39/NextTransformer/tree/57d999480da568d36ab0dfd81a304711c63bcbd2) contains the earlier memory plugins, configurations and tests. The reports below link to the original implementations.

[Flat-PA](../../../docs/runs/2026-12-20-flat-pa.md) keeps the Flat read and position step. It replaces the learned memory write with a minimum-change projection that skips updates when the current direction is already covered.

[Flat-Complement](../../../docs/runs/2026-12-20-flat-complement.md) retains all six Flat controls and uses a seventh token-dependent scalar to remove a fraction of the candidate memory parallel to the new position.

[Complement-Group16](../../../docs/runs/2026-12-21-complement-group16.md) gives 16 channel groups independent retention gates before projecting the whole memory candidate.

[Flat-Complement-Increment](../../../docs/runs/2026-12-20-flat-complement-increment.md) applies that projection only to the new write. The retained memory passes through with its original β decay.

[Flat-Aligned](../../../docs/runs/2026-12-20-flat-aligned.md) first retains a fraction of the old memory. It corrects the difference between this prior and the current displacement only in directions orthogonal to the branch input.

[Flat-Complement-Delta](../../../docs/runs/2026-12-20-flat-complement-delta.md) uses Aligned's five controls to correct a scalar prediction along the part of the current displacement orthogonal to the new position.

[Flat-Delta-Erase and Flat-Delta-Group16](../../../docs/runs/2026-12-20-flat-delta-gates.md) separately test independent erase and write rates and 16 retention rates with one full-width Delta correction.

[Group16-h0 and state-dependent Delta](../../../docs/runs/2026-12-20-flat-delta-feedback.md) test a shared initial embedding in Group16 and a memory-dependent correction direction in the original Delta.

[Flat-TTT-MLP](../../../docs/runs/2026-12-20-flat-ttt-mlp.md) treats each token's second vector as the weights of 12 small predictors. Each sublayer reads the predicted displacement and updates the weights from the realized displacement.

[Flat Kalman Delta](../../../docs/runs/2026-12-20-flat-kalman.md) estimates the correction gain from a predicted variance. The isotropic and diagonal plugins use one and D variance entries per token respectively.

[Group16-Add and Group16-SD](../../../docs/runs/2026-12-21-group16-add-sd.md) isolate the prediction subtraction and test whether the retention gates benefit from directly observing memory and displacement.

[Group16-Raw](../../../docs/runs/2026-12-21-group16-raw-step.md) uses the full position step to form the Delta key and target while preserving the 16 retention gates.

[MemRes-D-NoSoftNorm and MemRes-CD](../../../docs/runs/2026-12-21-group16-norm-dual.md) test raw branch outputs and a memory update that corrects the same candidate along two orthogonal directions.

[MemRes-D-SingleNorm](../../../docs/runs/2026-12-21-group16-single-read.md) keeps the raw branch output and removes the second normalization of the rounded lookahead.

[Local-G16, Bias-G16 and H0-G16](../../../docs/runs/2026-12-21-single-norm-variants.md) separately vary the scope of each retention predictor, its initial bias and the initial memory on the SingleNorm baseline.

## Experiment archive

The tag [`archive/chord-experiments-20261220`](https://github.com/lululu39/NextTransformer/tree/8659882dce9f1e296f8e328167523a7d51bf8d4b) preserves the pre-cleanup tree, including [method plugins](https://github.com/lululu39/NextTransformer/tree/8659882dce9f1e296f8e328167523a7d51bf8d4b/nexttransformer/methods), [configs](https://github.com/lululu39/NextTransformer/tree/8659882dce9f1e296f8e328167523a7d51bf8d4b/configs/residual), tests and dependency lock. To inspect that tree from a clone without switching the current checkout, use a separate worktree.

```sh
git fetch origin tag archive/chord-experiments-20261220
git worktree add --detach .agent-work/chord-archive archive/chord-experiments-20261220
```

| Experiments | Reports and reproduction details |
|---|---|
| Direction and velocity controls | [B and TMMFormer](../../../docs/runs/2026-12-18-dense-momentum-4k.md) · [C and Flat](../../../docs/runs/2026-12-18-dense-position-and-flat.md) · [Step memory, anchor and velocity-first](../../../docs/runs/2026-12-18-dense-speed-memory.md) |
| Flat controls | [No velocity](../../../docs/runs/2026-12-18-dense-flat-no-velocity-2k.md) · [Position normalization](../../../docs/runs/2026-12-19-dense-flat-hnorm.md) |
| Spherical motion | [Arc](../../../docs/runs/2026-12-19-dense-arc-transport.md) · [Arc-angle](../../../docs/runs/2026-12-19-dense-arc-angle.md) · [Arc-exp-force](../../../docs/runs/2026-12-19-dense-arc-exp-force.md) |
| Other residual updates | [EndpointRes](../../../docs/runs/2026-12-19-dense-endpoint-residual.md) · [Rotational Memory](../../../docs/runs/2026-12-19-dense-rotational-memory.md) · [Joint Rotation](../../../docs/runs/2026-12-19-dense-joint-rotation.md) |

Earlier methods were already archived before this tag. See [the earlier variants](https://github.com/lululu39/NextTransformer/tree/85e2166721afe4177bda915368d725830c47de18/nexttransformer/methods) and the [fixed-zero Ambient run](../../../docs/runs/2026-12-19-dense-ambient-zero.md). Use the training revision in each report for exact reproduction. For example, [the original Flat run](https://github.com/lululu39/NextTransformer/tree/e53436e50c035f33c214995bfa4c546e175f6c65) uses an older kernel import path. The cleaned plugin accepts its weights with the same parameter names and shapes.
