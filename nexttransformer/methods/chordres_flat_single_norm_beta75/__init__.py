"""Initialize all 16 independent sigmoid retention gates at 0.75."""
import math

import torch

from nexttransformer.methods.chordres_flat_group16_single_norm import (
    FlatGroup16SingleNorm, SingleNormSite, frozen as frozen,
)


class Beta75Site(SingleNormSite):
    def __init__(self, width, terminal):
        super().__init__(width, terminal)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        if hasattr(self, "write_bias"):
            # Layout: beta[0], eta, beta[1:16]. Leave eta at sigmoid(0).
            self.write_bias.fill_(math.log(3.))
            self.write_bias[1].zero_()


class SingleNormBeta75(FlatGroup16SingleNorm):
    site_class = Beta75Site


model = SingleNormBeta75
