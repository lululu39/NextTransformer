"""Initialize the shared step from the number of attention and FFN updates."""
import math

import torch

from nexttransformer.methods.velres_simple_g16_alpha_sum_lambda import (
    ffn as ffn, frozen as frozen, model as model,
)


def check(config):
    if type(config.option("alpha_power")) not in (int, float) or config.option("alpha_power") not in (.5, 1.):
        raise ValueError("alpha_power must be 0.5 or 1.0")


@torch.no_grad()
def init(model):
    alpha = (2 * model.config.n_layer) ** -model.config.option("alpha_power")
    bias = math.log(alpha / (2. - alpha))
    for site in model.residual_maps[:-1]:
        site.bias[48] = bias
