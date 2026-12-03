"""Four independent Chord groups whose scalar controllers observe all channels."""

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.chordres_channel_groups4 import (
    GROUPS,
    FourGroupChord,
    GroupedSite,
    frozen as frozen,
)
from nexttransformer.methods.chordres_channel_groups4_beta_ladder import init as init
from nexttransformer.methods.chordres_token_controls_joint_rms import GATE_EPS


def coefficients(z, bias, scales):
    mu = z[..., :1] * scales[:, 0:1] + bias[:, :1]
    raw = z[..., 1:3] * scales[:, 1:2] + bias[:, 1:3]
    pivot = raw.detach().clamp_min(0)
    steps = pivot + ((-pivot).exp() + (raw - pivot).exp()).log()
    if bias.size(-1) == 3:
        retention = torch.full_like(mu, 0.5)
        gains = torch.full_like(steps, 0.5)
    else:
        retention = (z[..., 3:4] * scales[:, 2:3] + bias[:, 3:4]).sigmoid()
        gains = z[..., 4:6] * scales[:, 2:3] + bias[:, 4:6]
    return torch.cat((mu, steps, retention, gains), -1)


def reference_projection(h, weight):
    x = h.to(weight.dtype)
    x = x * (x.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt()
    z = F.linear(x.flatten(-2), weight.flatten(0, 1))
    return z.unflatten(-1, weight.shape[:2])


def reference_read(h, v, weight, bias, scales):
    from nexttransformer.models.backbone import norm

    c = coefficients(reference_projection(h, weight), bias, scales)
    off = c[..., :1] * v.to(c.dtype)
    preview = (h.to(c.dtype) + off) * (1 + off.square().mean(-1, keepdim=True)).rsqrt()
    return norm(preview.to(h.dtype)), c


class FullReadSite(GroupedSite):
    def __init__(self, width, terminal):
        super().__init__(width, terminal)
        self.token_weight = nn.Parameter(
            torch.zeros(GROUPS, 3 if terminal else 6, width)
        )

    def forward(self, h, v):
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import FullProjection, Preview, effective_controls

            z = FullProjection.apply(h, self.token_weight)
            c = effective_controls(z, self.bias, self.mix_scales)
            return Preview.apply(h, v, c[..., 0].contiguous()), c
        return reference_read(h, v, self.token_weight, self.bias, self.mix_scales)


class FullReadChord(FourGroupChord):
    def __init__(self, config):
        super().__init__(config)
        count = len(self.residual_maps)
        self.residual_maps = nn.ModuleList(
            FullReadSite(config.width, i == count - 1) for i in range(count)
        )


model = FullReadChord
