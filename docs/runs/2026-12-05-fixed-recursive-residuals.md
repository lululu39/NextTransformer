# Fixed-recursive Block AttnRes and mHC

Both controls use the same 15 physical blocks and 24 block visits as fixed-recursive Chord. Three prelude blocks precede two passes over the same nine core blocks, followed by three coda blocks. The physical block owns its attention, FFN, value embedding and residual parameters. The SSSL attention windows follow virtual depth. Each method uses its native residual readout, which replaces the original residual, x0 and backout scalars.

- Block AttnRes shares each physical sublayer's query across the two passes. The eight history groups cover three virtual blocks each. Completed sums and the current partial sum continue through the pass boundary. One final query reads the full history. [Configuration](../../configs/looped/attnres_fixed_recursive.json)
- mHC carries four streams through both passes. Each physical attention or FFN has one shared mHC site. Gates start at 0.01 and use 20 column-first log-Sinkhorn iterations. The final streams are summed before the head. [Configuration](../../configs/looped/mhc_fixed_recursive.json)

## Calibration

The selection adapter passes the official `fixed_recursive` shell to the upstream depth search and audits each candidate with the corresponding residual. It uses the upstream finite-difference FFN slope, the registered 128-wide grid and the native final configuration audit. The selection provenance in each proof records the initial cost and structural trials. [Selection command](../../launch/calibrate_recursive_residuals.py)

| Control | Initial FFN | Initial FLOPs gap | Selected shared core | Selected FFN | Final FLOPs gap | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Block AttnRes | 6,144 | −0.081% | 9 | 6,144 | −0.081% | 928,038,584 |
| mHC | 6,144 | +1.012% | 9 | 6,016 | −0.204% | 926,517,218 |

The anchor is 4,672,398,325 FLOPs per input token. Block AttnRes met the 1% threshold at the starting width. For mHC, an eight-block core at FFN 6,144 measured 4,357,175,568 FLOPs/token. The nine-block core remained closer to the anchor, so the width search selected 6,016. [AttnRes proof](../../evidence/costs/recursive-residuals/attnres_fixed_recursive.json) · [mHC proof](../../evidence/costs/recursive-residuals/mhc_fixed_recursive.json)

```sh
python -m launch.calibrate_recursive_residuals \
  --cache .agent-work/recursive-cost-cache \
  --results evidence/costs/recursive-residuals
```

## Bounded execution checks

The research launcher selects the same NeMo residual kernels as the corresponding ordinary controls. On eight devices, both calibrated models completed two full optimizer updates on packed training data, with native CORE-22 between them. Each task used 32 examples with the normal 2,048-token limit. The gradient checks also exercised both models with eight-rank FSDP and nonzero output projections. Forward states and gradients on the debug models matched an expanded native residual stack with tied physical parameters. [Backend selection](../../nexttransformer/runtime/residual_kernels/README.md) · [Regression test](../../tests/test_recursive_residuals.py)

| Control | Peak training allocation per rank | Peak CORE allocation per rank |
| --- | ---: | ---: |
| Block AttnRes | 42.85 GiB | 11.40 GiB |
| mHC | 59.41 GiB | 11.38 GiB |

The measurements used seed 42, BF16, a microbatch of eight 2,048-token rows per rank and 1,048,576 tokens per optimizer update. CPU offload was disabled.
