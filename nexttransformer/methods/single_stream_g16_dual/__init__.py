"""One full-width projection for aligned G16 skip and write gates."""
import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_forgetting import ForgetGate
from nexttransformer.methods.single_stream_g16_uniform import UniformG16, frozen as frozen


def reference_update(h, q, branch, weight, bias):
    dtype = torch.promote_types(q.dtype, torch.float32)
    gates = F.linear(q.to(dtype), weight.to(dtype), bias.to(dtype)).sigmoid()
    beta, write = gates.split(16, dim=-1)
    alpha = 2 * write
    skip = beta.unsqueeze(-1) * h.unflatten(-1, (16, -1))
    update = alpha.unsqueeze(-1) * branch.unflatten(-1, (16, -1))
    return (skip + update).flatten(-2).to(h.dtype), (beta.detach(), alpha.detach())


class DualGate(ForgetGate):
    def __init__(self, width, block):
        if width % 16:
            raise ValueError("Single-stream G16 requires a width divisible by 16")
        super().__init__(width, outputs=32)

    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        self.bias[16:].zero_()

    def forward(self, h, q, branch):
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import DualWrite
            y, gates = DualWrite.apply(h, q, branch, self.weight, self.bias)
            return y, gates.split(16, dim=-1)
        return reference_update(h, q, branch, self.weight, self.bias)


class DualG16(UniformG16):
    make_gate = DualGate


model = DualG16
