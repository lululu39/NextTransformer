"""Independent full-channel read, retention and write gates with rank-16 maps."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g16_dual_step_read import (
    GROUPS, ROWS, ReadStepG16, ffn as ffn, frozen as frozen,
)
from nexttransformer.methods.single_stream_forgetting import SingleStreamForgetting
from nexttransformer.models.backbone import norm


def broadcast_matrix(width, *, device=None, dtype=None):
    if width % GROUPS:
        raise ValueError("R16 requires a width divisible by 16")
    return torch.eye(GROUPS, device=device, dtype=dtype).repeat_interleave(width // GROUPS, 0)


def reference(x, weight, alpha_bias, scale, up_beta, up_eta, up_mu, bias_beta, bias_eta, bias_mu):
    z = F.linear(x.to(weight.dtype), weight)
    zb, ze, zm, za = z.split((16, 16, 16, 1), -1)
    beta = F.linear(zb, up_beta, bias_beta).sigmoid()
    eta = 2 * F.linear(ze, up_eta, bias_eta).sigmoid()
    mu = 2 * F.linear(zm, up_mu, bias_mu).sigmoid()
    alpha = 2 * (scale * za + alpha_bias).sigmoid()
    return (mu * x).to(x.dtype), (beta, eta, mu, alpha)


class ChannelGate(nn.Module):
    def __init__(self, width, block):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(ROWS, width))
        self.alpha_bias = nn.Parameter(torch.empty(1))
        self.scale = nn.Parameter(torch.empty(1))
        self.up_beta = nn.Parameter(torch.empty(width, GROUPS))
        self.up_eta = nn.Parameter(torch.empty(width, GROUPS))
        self.up_mu = nn.Parameter(torch.empty(width, GROUPS))
        self.bias_beta = nn.Parameter(torch.empty(width))
        self.bias_eta = nn.Parameter(torch.empty(width))
        self.bias_mu = nn.Parameter(torch.empty(width))
        self.statistics = None
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.weight.zero_()
        self.alpha_bias.fill_(math.log(.05 / 1.95))
        self.scale.fill_(.01)
        self.bias_beta.fill_(math.log(99.))
        self.bias_eta.zero_()
        self.bias_mu.zero_()
        p = broadcast_matrix(self.weight.size(1), device=self.weight.device, dtype=self.weight.dtype)
        for up in (self.up_beta, self.up_eta, self.up_mu):
            up.copy_(p)

    def forward(self, x):
        if x.is_cuda and x.dtype == torch.bfloat16 and x.size(-1) == 1536:
            from .kernels import Read
            return Read.apply(x, self.weight, self.alpha_bias, self.scale, self.up_mu, self.bias_mu, self.statistics)
        return reference(x, self.weight, self.alpha_bias, self.scale, self.up_beta, self.up_eta, self.up_mu,
                         self.bias_beta, self.bias_eta, self.bias_mu)

    def apply_branch(self, h, branch, *args, prepare_next=False):
        q, controls = self(norm(h))
        f = branch(q, *args)
        if isinstance(controls, tuple):
            beta, eta, _, alpha = controls
            return (beta * h + eta * (alpha * f)).to(h.dtype)
        from .kernels import Write
        return Write.apply(h, f, controls, self.up_beta, self.up_eta, self.bias_beta, self.bias_eta, self.statistics)


class ChannelStepR16(SingleStreamForgetting):
    make_gate = ChannelGate
    _ordinary_hidden = ReadStepG16._ordinary_hidden


model = ChannelStepR16
