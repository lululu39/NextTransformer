"""Four-group Chord with different initial velocity retention in each group."""
import math

import torch

from nexttransformer.methods.chordres_channel_groups4 import (
    FourGroupChord as model,
    frozen as frozen,
)

INITIAL_RETENTIONS = (0.2, 0.4, 0.6, 0.8)


@torch.no_grad()
def init(model):
    """Set each nonterminal site's trainable retention logits after the native reset."""
    logits = model.residual_maps[0].bias.new_tensor(
        [math.log(p / (1.0 - p)) for p in INITIAL_RETENTIONS]
    )
    for site in model.residual_maps[:-1]:
        site.bias[:, 3].copy_(logits)
