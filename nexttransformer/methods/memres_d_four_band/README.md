# Four-band MemRes-D

[Default config](../../../configs/residual/memres_d_four_band.json) · [Initializer](./__init__.py) · [Equations and shared implementation](../memres_d_beta75/README.md) · [Gate test](../../../tests/test_memres_d_four_band.py) · [Training record](../../../docs/runs/2026-12-22-memres-d-four-band.md)

Select `memres_d_four_band` for new Dense memory experiments. The initial position is the output of the embedding and smear path, and memory starts at zero. Each token carries one position and one memory vector across depth.

Each of 45 writing sublayers has 16 independent full-channel retention projections. The [initializer](./__init__.py) sets their sigmoid biases after initializing the shared model. The four bands only determine starting values. The projections and biases remain independently trainable.

| Groups | Initial β |
|---|---:|
| 1–4 | 0.2 |
| 5–8 | 0.4 |
| 9–12 | 0.6 |
| 13–16 | 0.8 |

The shared Delta write rate starts at 0.5. The final FFN only writes position. Use the original method ID and pinned training source for checkpoint resumes.

The [all-0.75 control](../../../configs/residual/memres_d_beta75.json) uses the same state layout, kernels, parameter count, and optimizer groups.
