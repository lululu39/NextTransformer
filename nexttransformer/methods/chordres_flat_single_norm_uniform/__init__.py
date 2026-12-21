"""Initialize the 16 full-input retention gates uniformly in probability space."""
import math

import torch

from nexttransformer.methods.chordres_flat_group16_single_norm import (
    FlatGroup16SingleNorm, SingleNormSite, frozen as frozen,
)

INITIAL_RETENTIONS = tuple(.2 + .6 * i / 15 for i in range(16))


class UniformSite(SingleNormSite):
    def __init__(self, width, terminal):
        super().__init__(width, terminal)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        if hasattr(self, "write_bias"):
            logits = [math.log(p / (1. - p)) for p in INITIAL_RETENTIONS]
            # The shared Delta write rate sits between beta[0] and beta[1].
            logits.insert(1, 0.)
            self.write_bias.copy_(self.write_bias.new_tensor(logits))


class SingleNormUniform(FlatGroup16SingleNorm):
    site_class = UniformSite


model = SingleNormUniform
