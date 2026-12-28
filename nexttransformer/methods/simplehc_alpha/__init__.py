"""Two-stream SimpleHC with a token-dependent scalar step on each branch."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.simplehc import SimpleHC, frozen as frozen


class BranchStep(nn.Module):
    """Scale a branch before either the within-group correction or the group write."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, width))
        self.bias = nn.Parameter(torch.empty(1))
        self.scale = nn.Parameter(torch.empty(1))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.weight.zero_()
        self.bias.fill_(math.log(.05 / 1.95))
        self.scale.fill_(.01)

    def forward(self, q, u):
        if q.is_cuda and q.dtype == u.dtype == torch.bfloat16 and q.size(-1) == 1536:
            from .kernels import Scale
            return Scale.apply(q, u, self.weight, self.bias, self.scale)
        logit = F.linear(q.to(self.weight.dtype), self.weight) * self.scale + self.bias
        alpha = 2 * logit.sigmoid()
        return (u * alpha).to(u.dtype), alpha

    def modulate(self, module, args, output):
        # The reference and Fast backends both pass the current normalized
        # D-vector as the first argument of attention and MLP.
        return self(args[0], output)[0]


class ScaledSimpleHC(SimpleHC):
    def __init__(self, config):
        super().__init__(config)
        branches = iter(branch for layer in self.transformer.h for branch in (layer.attn, layer.mlp))
        for gates in self.residual_maps:
            # Register under residual_maps to use the native auxiliary AdamW group.
            gates.steps = nn.ModuleList(BranchStep(config.width) for _ in range(gates.size))
            for step in gates.steps:
                next(branches).register_forward_hook(step.modulate)


model = ScaledSimpleHC
