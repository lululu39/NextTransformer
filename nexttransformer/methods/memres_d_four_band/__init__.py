"""Initialize consecutive groups of four without tying any retention parameters."""
import math

import torch

from nexttransformer.methods.memres_d_beta75 import MemResD as model, frozen as frozen


@torch.no_grad()
def init(model):
    # The shared Delta write logit sits between retention groups 0 and 1.
    logits = [math.log(p / (1. - p)) for p in (.2, .4, .6, .8) for _ in range(4)]
    bias = model.residual_maps[0].write_bias.new_tensor(logits)
    for site in model.residual_maps[:-1]:
        site.write_bias[0].copy_(bias[0])
        site.write_bias[2:].copy_(bias[1:])
