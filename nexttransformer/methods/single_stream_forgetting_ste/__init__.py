"""Straight-through skip gradient for the scalar single-stream forgetting control."""
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_forgetting import (
    ForgetGate, SingleStreamForgetting, frozen as frozen,
)


def reference_update(h, q, branch, weight, bias):
    dtype = torch.promote_types(q.dtype, torch.float32)
    beta = F.linear(q.to(dtype), weight.to(dtype), bias.to(dtype)).sigmoid()
    y = h.to(dtype) + branch - (1 - beta) * h.detach()
    return y.to(h.dtype), beta


class STEGate(ForgetGate):
    def forward(self, h, q, branch):
        update = reference_update
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import StraightThroughAdd
            update = StraightThroughAdd.apply
        return update(h, q, branch, self.weight, self.bias)


class SingleStreamSTE(SingleStreamForgetting):
    @staticmethod
    def make_gate(width, block):
        return STEGate(width)


model = SingleStreamSTE
