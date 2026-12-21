"""Initialize the 16 independently trainable retention gates at four rates."""
import math

import torch

from nexttransformer.methods.chordres_flat_group16_single_norm import (
    FlatGroup16SingleNorm, SingleNormSite, frozen as frozen,
)

INITIAL_RETENTIONS = (.2, .4, .6, .8)


class BiasSite(SingleNormSite):
    def __init__(self, width, terminal):
        super().__init__(width, terminal)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        if hasattr(self, "write_bias"):
            # Storage order: beta[0], eta, beta[1:16]. Keep the eta logit zero.
            logits = [math.log(p / (1. - p)) for p in INITIAL_RETENTIONS for _ in range(4)]
            logits.insert(1, 0.)
            self.write_bias.copy_(self.write_bias.new_tensor(logits))


class SingleNormBias(FlatGroup16SingleNorm):
    site_class = BiasSite


model = SingleNormBias
