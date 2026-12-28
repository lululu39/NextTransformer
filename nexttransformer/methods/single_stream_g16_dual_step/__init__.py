"""Retain both G16 gates and scale the raw branch by one independent step."""
import torch

from nexttransformer.methods.simplehc_alpha import BranchStep
from nexttransformer.methods.single_stream_g16_dual import (
    DualG16, DualGate, frozen as frozen, reference_update,
)


class DualStepGate(DualGate):
    def __init__(self, width, block):
        super().__init__(width, block)
        self.step = BranchStep(width)

    def forward(self, h, q, branch):
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.single_stream_g16_dual.kernels import DualWrite
            y, gates, alpha = DualWrite.apply(h, q, branch, self.weight, self.bias,
                                              self.step.weight, self.step.bias, self.step.scale)
            beta, eta = gates.split(16, dim=-1)
        else:
            u, alpha = self.step(q, branch.to(self.step.weight.dtype))
            y, (beta, eta) = reference_update(h, q, u, self.weight, self.bias)
        return y, (beta, eta, alpha.detach())


class DualG16Step(DualG16):
    make_gate = DualStepGate


model = DualG16Step
