# Instructions for coding agents

NextTransformer is built to be worked on by AI agents as well as people. If you are an agent working in this
repository, follow these rules in addition to the user's request.

## The contract

Dense methods train under one fixed protocol: the same data, data order, tokenizer, 2,048-token context,
49.152B input tokens, 1,048,576 tokens per update, 46,875 updates, seed 42, Muon + AdamW schedule, 189 validation
events and six full CORE-22 events. Training FLOPs per input token must stay within 1% of the SSSL anchor at
admission and within 2% cumulatively. Additive capacity-conservation admission (`dense-conservation-v1`) also caps
graph-traced lookup parameters at 704,643,072 (`14*V*d`), static buffers at 64 MiB, persistent training state at
32 GiB, and requires compute-parameter density `rho_compute >= 3.0 FLOPs/param/token` plus step-0 control-flow
parity (`<= 2%`). Never change any of these to help one method. The full contract is in the
[protocol documentation](https://interactive-active-ai.github.io/NextTransformer/docs/protocol/overview/).

MoE has its own [4K protocol](moe/PROTOCOL.md). Its main 240 TPP budgets are `d768-240tpp` and `d1024-240tpp`.
Use `moe/methods/`, `moe/configs/<track>/`, the matching cost proof and run audit under `moe/evidence/`,
and a formal export under `moe/results/<track>/`. MoE admission (`moe-conservation-v1`) strictly bans value embeddings and any extra lookup tables (only backbone
`embed.weight` is allowed), caps static buffers at 64 MiB, and bounds total parameters (`<= 1.50x` baseline) and
persistent training state (`<= 1.60x` baseline). Run `python -m moe.audit --check`. The observatory reads these
artifacts directly. Each Dense or MoE budget has its own metric definitions and comparison baseline.

## Adding a Dense method

- Add it as a plugin under `nexttransformer/methods/<method>/` ([plugin guide](https://interactive-active-ai.github.io/NextTransformer/docs/guides/plugins/)).
  Do not edit shared model files, the trainer, evaluation, data pipeline, cost ledger, `nexttransformer/models/backbone.py`
  or `nanochat/`.
- Calibrate it with `python -m nexttransformer.protocol.calibrate --methods <method> ...` and keep
  `python -m nexttransformer.protocol.fingerprint` passing.
- Select candidates with training loss or the dev split (`shard_06541.parquet`). The validation shard and CORE-22
  are reserved for the formal run.

## VelRes training on this fork

- Call the method **VelRes (Velocity Residual)**. Use `velres` in new run names.
  Preserve the existing `memres_*_momentum*` method IDs, checkpoint keys and historical run names.
- Use [signed VelRes](configs/residual/velres_signed.json) by default. Predict controls
  per token from h. Use the same bounded signed read (μ = 2 tanh(z/2), velocity
  τ = 0.05) at sublayers and after the last position update. Keep the identity
  path in h, two directional gains in [0, 2] initialized at 0.05, four-band G16
  retention and the unprojected velocity write. Reuse the final RMSNorm once.
- For new ports, follow the corresponding Chord backbone, initialization order
  and optimizer grouping. [MoE VelRes](moe/configs/d1024-240tpp/velres.json)
  uses the native learned RMSNorm and GatedNorm on each read, including the head.
  Its matrices use MuonH with normal initialization (std 0.006) and its biases
  and scales use Adam. Keep zero initial velocity, zero read biases and 0.01
  modulation scales. Dense retains its original zero-matrix initialization.
- Use the shared `MomentumSite.step` for every new VelRes integration,
  including Dense, MoE and recursive blocks. Use the fused
  backward for CUDA BF16 training. Keep existing runs and their resumes on
  their pinned code, including four-band run `a1023078` at `649713d`.

## Dense residual research on this fork

- Use [signed VelRes (four-band G16)](configs/residual/velres_signed.json) for
  new Dense residual-memory runs. Start h at the smear output and m at zero.
  Keep the single normalized lookahead, raw branch output and directional
  position steps. Add the full displacement to h and write it to retained
  memory with a token-dependent rate initialized at 0.5. Each of the 16
  dynamic retention gates reads all channels. Initialize four consecutive
  gates at each of 0.2, 0.4, 0.6 and 0.8.
  Keep G16 Uniform, G1, G4 and G16 Static as named controls. See the
  [method guide and experiment archive](nexttransformer/methods/memres_g16_momentum/README.md).
- [Flat](configs/residual/chordres_flat.json), Chord and MH-Chord remain
  comparison baselines. Preserve the pinned method and revision for resumes.
- Default new Chord runs to simple tangent projection (project-only). Keep
  the position on the unit-RMS sphere and project the velocity update to the
  tangent plane at the new position. Use ambient velocity for named ablations.
- Use [fixed zero initial velocity](configs/residual/chordres_update_soft_force.json)
  by default. Each token starts with v0 = 0 and updates its velocity across
  depth. The [completed 49.152B-token run](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5)
  is the reference for this default. The multi-head Chord variant uses
  [four group-local heads](configs/residual/chordres_channel_groups4_beta_ladder.json)
  and initial retentions of 0.2, 0.4, 0.6 and 0.8. Both use soft force at τ=0.05.
  Historical variants and their original launchers are available at
  [the pre-cleanup revision](https://github.com/lululu39/NextTransformer/tree/85e2166721afe4177bda915368d725830c47de18).
- Use six h-only, token-dependent controls as the default for new Chord runs:
  lookahead μ, parallel and perpendicular position steps, old-velocity
  retention β, and parallel and perpendicular velocity-write gains. The final
  sublayer only consumes the read and position controls.
- Use native zero attention output and MLP down projections, h-only dynamic
  matrices initialized at zero, and three learnable modulation scales per
  consumed site starting at 0.01. Preserve the native attention value
  embeddings and smear. For new default runs, use the native
  `nexttransformer.train` optimizer: static biases, h-only projection weights and
  modulation scales share auxiliary AdamW with base LR 0.0006, or
  0.000848528137423857 peak at the registered global batch. The historical
  research control `2574b7dc` used static peak 0.0024494897427831783.
- Keep named controls, historical runs, their initialization, and checkpoint
  configs intact. Document protocol exceptions separately for upstream submissions.

## Residual comparison backends on this fork

- For new Dense and fixed-recursive mHC and Block AttnRes runs, prefer the
  upstream exact residual operators via the fork launcher. Use only
  `hyper_connection` for mHC and `depth_attention` for AttnRes, with or without
  attention VE. Preserve the original backend and pinned code on resume.
  Keep the completed Standard and AttnRes Loop results. Revisit the paused
  NeMo Loop mHC separately if the owner requests a fresh comparison.
  See the [backend mapping](nexttransformer/runtime/residual_kernels/README.md).

## Experiment queues

- On an individual training or evaluation failure, record its traceback, last complete checkpoint and job status, then immediately hand the GPUs to the next authorized independent job. Keep explicit dependencies and cancellation requests. Resume a failed job separately in the order the owner requests.
- Consider the impact on the run’s evaluations for every change. Limit checks to the scope the owner requests. For a new backend used with CORE, exercise the real variable-length scorer across its 22 tasks and verify that training resumes afterward.

## Running things

- Dense uses `python -m nexttransformer.train` and MoE uses `python -m moe.train`. Both default to research mode; leaderboard runs need `--formal` and an
  admitted configuration (run `python -m nexttransformer.checks.preflight --config <config> --control-flow` on CPU
  before launching a formal run; `--formal` also enforces admission and step-0 control-flow parity automatically).
  Research runs are never published.
- Bounded checks only, unless the user explicitly asks for a full training run. Check GPU occupancy first and do not
  disturb other jobs, data, checkpoints or caches.
- Before a pull request: `python -m nexttransformer.checks.changes --base origin/main` and `python -m pytest -q -n auto`.

## Arena entries

If you were given the [arena task](https://interactive-active-ai.github.io/NextTransformer/docs/arena/task/), the
[arena rules](https://interactive-active-ai.github.io/NextTransformer/docs/arena/rules/) also bind you. Record every
candidate, formal launch and human intervention truthfully in the disclosure card.

## Hygiene

- Code, comments and documentation in English.
- Disposable scripts and logs go in `.agent-work/` (ignored). Never commit credentials, datasets, checkpoints, caches,
  machine names or absolute local paths.
- Do not rewrite published results, audits or cost proofs.
