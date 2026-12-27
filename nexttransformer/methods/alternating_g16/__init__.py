"""Alternate the eight gated groups by block while preserving a single residual state."""
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_forgetting import (
    ForgetGate, SingleStreamForgetting, frozen as frozen,
)


def reference_update(h, q, branch, weight, bias, parity):
    dtype = torch.promote_types(q.dtype, torch.float32)
    beta = F.linear(q.to(dtype), weight.to(dtype), bias.to(dtype)).sigmoid()
    # Pair groups (0, 1), (2, 3), ... and select the same half of each pair.
    a, b = h.unflatten(-1, (8, 2, h.size(-1) // 16)).unbind(-2)
    halves = (a, beta[..., None] * b) if parity else (beta[..., None] * a, b)
    skip = torch.stack(halves, dim=-2).flatten(-3)
    return (skip + branch).to(h.dtype), beta.detach()


class AlternatingGate(ForgetGate):
    def __init__(self, width, block):
        if width % 16:
            raise ValueError("The 16 channel groups must have equal width")
        super().__init__(width, outputs=8)
        self.parity = block % 2

    def forward(self, h, q, branch):
        update = reference_update
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import AlternatingAdd
            update = AlternatingAdd.apply
        return update(h, q, branch, self.weight, self.bias, self.parity)


class AlternatingG16(SingleStreamForgetting):
    make_gate = AlternatingGate


model = AlternatingG16
