"""Full-width token gates with VelRes's four retention bands on a single stream."""
import math

import torch
from torch.nn import functional as F

from nexttransformer.methods.memres_g16_momentum import FOUR_BAND
from nexttransformer.methods.single_stream_forgetting import (
    ForgetGate, SingleStreamForgetting, frozen as frozen,
)


def reference_update(h, q, branch, weight, bias):
    dtype = torch.promote_types(q.dtype, torch.float32)
    beta = F.linear(q.to(dtype), weight.to(dtype), bias.to(dtype)).sigmoid()
    skip = h.unflatten(-1, (16, -1)) * beta.unsqueeze(-1)
    return (skip.flatten(-2) + branch).to(h.dtype), beta.detach()


class GroupGate(ForgetGate):
    def __init__(self, width, block):
        if width % 16:
            raise ValueError("Single-stream G16 requires a width divisible by 16")
        super().__init__(width, outputs=16)

    @torch.no_grad()
    def reset_parameters(self):
        self.weight.zero_()
        self.bias.copy_(self.bias.new_tensor([math.log(p / (1 - p)) for p in FOUR_BAND]))

    def forward(self, h, q, branch):
        update = reference_update
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import GroupAdd
            update = GroupAdd.apply
        return update(h, q, branch, self.weight, self.bias)


class SingleStreamG16(SingleStreamForgetting):
    make_gate = GroupGate


model = SingleStreamG16
