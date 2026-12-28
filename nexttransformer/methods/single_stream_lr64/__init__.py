"""Full-channel retention and write gates. Each path has its own bottleneck."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.single_stream_forgetting import SingleStreamForgetting, frozen as frozen

RANK = 64


def reference_update(h, q, branch, down, up, bias):
    x = F.linear(q, down.to(q.dtype))
    xb, xa = x.chunk(2, dim=-1)
    beta = (F.linear(xb, up[0].to(q.dtype)) + bias[0]).sigmoid()
    alpha = 2 * (F.linear(xa, up[1].to(q.dtype)) + bias[1]).sigmoid()
    return (beta * h + alpha * branch).to(h.dtype), (beta.detach(), alpha.detach())


class ChannelGate(nn.Module):
    rank = RANK
    statistics = None

    def __init__(self, width, block):
        super().__init__()
        self.down = nn.Parameter(torch.empty(2 * self.rank, width))
        self.up = nn.Parameter(torch.empty(2, width, self.rank))
        self.bias = nn.Parameter(torch.empty(2, width))
        self.reset_parameters()
        self.init_down()

    @torch.no_grad()
    def reset_parameters(self):
        self.up.zero_()
        self.bias[0].fill_(math.log(99.))
        self.bias[1].zero_()

    def init_down(self):
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, h, q, branch):
        if h.is_cuda and h.dtype == torch.bfloat16 and h.numel():
            from .kernels import ChannelWrite
            x = F.linear(q, self.down.to(q.dtype))
            y = ChannelWrite.apply(h, x, branch, self.up, self.bias, self.statistics)
            return y, None
        return reference_update(h, q, branch, self.down, self.up, self.bias)


def init(model):
    # The shell resets plugins before initializing the backbone. Draw the downs
    # afterwards so their random values cannot change the shared parameters.
    for gate in model.residual_maps:
        gate.init_down()


class ChannelResidual(SingleStreamForgetting):
    make_gate = ChannelGate


model = ChannelResidual
