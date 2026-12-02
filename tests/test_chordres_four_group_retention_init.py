from dataclasses import replace

import torch

from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model


def test_four_group_retention_is_the_only_initialization_change():
    cfg = debug_config("chordres_channel_groups4_beta_ladder", width=64)
    experiment = build_model(cfg, seed=42)
    parent = build_model(replace(cfg, method="chordres_channel_groups4"), seed=42)
    original = dict(parent.named_parameters())
    modified = dict(experiment.named_parameters())
    assert modified.keys() == original.keys()
    expected = torch.tensor([0.2, 0.4, 0.6, 0.8])
    changed = 0
    for name, p in modified.items():
        q = original[name]
        if name.startswith("residual_maps.") and name.endswith(".bias") and p.shape == (4, 6):
            torch.testing.assert_close(p[:, 3].sigmoid(), expected)
            assert torch.equal(q[:, 3], torch.zeros_like(q[:, 3]))
            assert torch.equal(p[:, :3], q[:, :3]) and torch.equal(p[:, 4:], q[:, 4:])
            changed += 1
        else:
            assert torch.equal(p, q), name
    assert changed == len(experiment.residual_maps) - 1
