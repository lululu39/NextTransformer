import torch

from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model


def test_four_group_retention_and_independent_writes():
    cfg = debug_config("chordres_channel_groups4_beta_ladder", width=64)
    experiment = build_model(cfg, seed=42)
    for site in experiment.residual_maps[:-1]:
        torch.testing.assert_close(site.bias[:, 3].sigmoid(), torch.tensor([.2, .4, .6, .8]))
        torch.testing.assert_close(site.bias[:, 4:], torch.full((4, 2), .5))
        assert site.token_weight.count_nonzero() == 0
    assert experiment.residual_maps[-1].bias.shape == (4, 3)
