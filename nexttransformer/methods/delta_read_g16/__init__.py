"""Grouped Delta reads with a recurrent memory of actual branch inputs."""

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.memres_g16_momentum import GATE_EPS
from nexttransformer.methods.velres_simple_g16 import GROUPS, TAU, Prepared, grouped_product, unit
from nexttransformer.methods.velres_simple_g16_alpha_sum import (
    SumSite, SumVelRes, ffn as ffn, frozen as frozen,
)


@torch.no_grad()
def init(model):
    # Break h || m at the second read, after the native initializer has run.
    bound = 3**0.5 * model.config.n_embd**-0.5
    nn.init.uniform_(model.transformer.h[0].attn.c_proj.weight, -bound, bound)


def reference_read(h, m, weight, bias, scales, *, coupled=True):
    x, v = h.to(weight.dtype), m.to(weight.dtype)
    gates_in = (x * (x.square().mean(-1, True) + GATE_EPS).rsqrt()
                + v * (v.square().mean(-1, True) + TAU**2).rsqrt())
    z = F.linear(gates_in, weight)
    scale = torch.cat((scales[:-1].repeat_interleave(GROUPS), scales[-1:]))
    gates = torch.sigmoid(z * scale + bias)
    strength = 1.
    if weight.size(0) == 3 * GROUPS + 1:
        beta, eta, fraction, alpha = gates.split((GROUPS, GROUPS, GROUPS, 1), -1)
        if coupled:
            # Guard the two finite-precision sigmoid endpoints to keep lambda < beta.
            beta = beta.clamp_min(2. * torch.finfo(beta.dtype).tiny)
            strength = beta * fraction.clamp_max(1. - torch.finfo(beta.dtype).eps / 2)
        else:
            strength = fraction
        gates = torch.cat((beta, eta, strength, 2 * alpha), -1)
        strength = strength.unsqueeze(-1)
    else:
        gates = torch.cat((gates[..., :-1], 2 * gates[..., -1:]), -1)

    x, v = (t.unflatten(-1, (GROUPS, -1)) for t in (x, v))
    vv = v.square().sum(-1, True)
    # No epsilon in a nonzero group's direction. The zero group has zero projection.
    coeff = (x * v).sum(-1, True) / torch.where(vv > 0, vv, 1.)
    return unit((x - strength * coeff * v).flatten(-2)).to(h.dtype), gates


def reference_write(h, m, force, q, gates):
    beta, eta = gates[..., :2 * GROUPS].chunk(2, -1)
    alpha = gates[..., -1:]
    return ((h + alpha * force).to(h.dtype),
            (grouped_product(beta, m) + grouped_product(eta, q)).to(m.dtype))


class DeltaReadSite(SumSite):
    soft_projection = False
    coupled = True

    def __init__(self, width, *, readout=False, scalar_step=True, velocity_gates=False):
        if readout:
            super().__init__(width, readout=True)
            return
        nn.Module.__init__(self)
        self.scalar_step = True
        self.gate_lambda = self.velocity_weight = None
        families = 3 if self.soft_projection else 2
        self.token_weight = nn.Parameter(torch.empty(families * GROUPS + 1, width))
        self.bias = nn.Parameter(torch.empty(families * GROUPS + 1))
        self.mix_scales = nn.Parameter(torch.empty(families + 1))
        self.reset_parameters()

    def boundary(self, h, m, force=None, q=None, gates=None):
        from .kernels import DeltaBoundary
        return DeltaBoundary.apply(h, m, force, q, gates, self.token_weight, self.bias, self.mix_scales, self.coupled)

    def forward(self, h, memory, *, for_write=False):
        if isinstance(memory, Prepared) or not self.scalar_step:
            return super().forward(h, memory, for_write=for_write)
        if h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            h, memory, q, gates = self.boundary(h, memory)
        else:
            q, gates = reference_read(h, memory, self.token_weight, self.bias, self.mix_scales,
                                      coupled=self.coupled)
        return (q, gates, h, memory) if for_write else (q, gates)

    def step(self, h, memory, branch, *args, next_site):
        q, gates, h, m = self(h, memory, for_write=True)
        force = branch(q, *args)
        if h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            y, v, next_q, controls = next_site.boundary(h, m, force, q, gates)
            return y, Prepared(v, next_q, controls)
        return reference_write(h, m, force, q, gates)


class DeltaRead(SumVelRes):
    site_type = DeltaReadSite


model = DeltaRead
