"""MemRes-D with 16 initial retention probabilities spaced from 0.2 to 0.8."""
import torch

from nexttransformer.methods.memres_d import MemResD as model, frozen as frozen


@torch.no_grad()
def init(model):
    # Keep the shared Delta write rate at slot 1 and interpolate in probability space.
    bias = model.residual_maps[0].write_bias
    logits = torch.linspace(.2, .8, 16, device=bias.device, dtype=bias.dtype).logit()
    for site in model.residual_maps[:-1]:
        site.write_bias[0].copy_(logits[0])
        site.write_bias[2:].copy_(logits[1:])
