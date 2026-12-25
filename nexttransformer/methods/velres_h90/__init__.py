"""Start all bounded VelRes reads with 90% position and 10% velocity."""
import math

import torch

from nexttransformer.methods.velres_bounded import BoundedVelRes as model, frozen as frozen


@torch.no_grad()
def init(model):
    # The sigmoid gives the velocity share, including the post-MLP prediction gate.
    bias = -math.log(9.)
    for site in model.residual_maps:
        site.mu.fill_(bias)
    model.residual_maps[-1].gamma_bias.fill_(bias)
