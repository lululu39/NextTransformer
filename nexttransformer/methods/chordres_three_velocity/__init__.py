"""Sphere-valued Chord with three independently retained tangent velocities."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.chordres_honly_mhc_mix import INITIAL_SCALE
from nexttransformer.methods.chordres_token_controls_joint_rms import GATE_EPS
from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU
from nexttransformer.methods.chordres_zero import ChordRes, frozen as frozen, unit_rms
from nexttransformer.models.backbone import norm


def coefficients(z, bias, scales):
    # Layout: mu, two position steps, three routing logits, then three
    # retentions, three parallel gains and three perpendicular gains.
    mu = z[..., :1] * scales[0] + bias[:1]
    steps = z[..., 1:3] * scales[1] + bias[1:3]
    pivot = steps.detach().clamp_min(0)
    steps = pivot + ((-pivot).exp() + (steps - pivot).exp()).log()
    weights = (z[..., 3:6] * scales[0]).softmax(-1)
    if bias.numel() == 3:
        return torch.cat((mu, steps, weights), -1)
    rates = (z[..., 6:9] * scales[2] + bias[3:6]).sigmoid()
    gains = z[..., 9:15] * scales[2] + bias[6:12]
    return torch.cat((mu, steps, weights, rates, gains), -1)


def reference_read(h, v, c):
    mean_v = (c[..., 3:6, None] * v.to(c.dtype)).sum(-2)
    offset = c[..., :1] * mean_v
    preview = (h.to(c.dtype) + offset) * (1 + offset.square().mean(-1, keepdim=True)).rsqrt()
    return norm(preview.to(h.dtype))


def reference_write(h, v, force, c):
    state_dtype = h.dtype
    h, v, force = (a.to(c.dtype) for a in (h, v, force))
    delta = force * (force.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()
    along = (v * delta.unsqueeze(-2)).mean(-1, keepdim=True) / v.square().mean(-1, keepdim=True).clamp_min(1e-12)
    projection = (c[..., 3:6, None] * along * v).sum(-2)
    nxt = unit_rms(h + c[..., 1:2] * delta + (c[..., 2:3] - c[..., 1:2]) * projection)
    if c.shape[-1] == 6:
        return nxt.to(state_dtype), None
    chord = nxt - h
    d = chord - (chord * nxt).mean(-1, keepdim=True) * nxt
    n = nxt.unsqueeze(-2)
    u = v - (v * n).mean(-1, keepdim=True) * n
    parallel = (d.unsqueeze(-2) * u).mean(-1, keepdim=True) / u.square().mean(-1, keepdim=True).clamp_min(1e-12)
    gp, gt = c[..., 9:12, None], c[..., 12:15, None]
    velocity = c[..., 6:9, None] * u + gt * d.unsqueeze(-2) + (gp - gt) * parallel * u
    return nxt.to(state_dtype), velocity.to(state_dtype)


class ThreeVelocitySite(nn.Module):
    def __init__(self, width, terminal):
        super().__init__()
        count = 6 if terminal else 15
        self.token_weight = nn.Parameter(torch.empty(count, width))
        self.bias = nn.Parameter(torch.empty(count - 3))
        self.mix_scales = nn.Parameter(torch.empty(2 if terminal else 3))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.token_weight.zero_()
        self.bias.zero_()
        self.bias[1:3].fill_(math.log(math.expm1(.05)))
        if self.bias.numel() == 12:
            self.bias[3] = math.log(.2 / .8)
            self.bias[5] = math.log(.9 / .1)
            self.bias[6:].fill_(.5)
        self.mix_scales.fill_(INITIAL_SCALE)

    def forward(self, h, v):
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import GateProjection, Read, fused_coefficients
            c = fused_coefficients(GateProjection.apply(h, self.token_weight), self.bias, self.mix_scales)
            return Read.apply(h, v, c), c
        x = h.to(self.token_weight.dtype)
        z = F.linear(x, self.token_weight) * (x.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt()
        c = coefficients(z, self.bias, self.mix_scales)
        return reference_read(h, v, c), c


class ThreeVelocityChord(ChordRes):
    def __init__(self, config):
        super().__init__(config)
        sites = 2 * config.n_layer
        self.residual_maps = nn.ModuleList(ThreeVelocitySite(config.width, i == sites - 1) for i in range(sites))

    def _ordinary_hidden(self, idx):
        x = self._embed_reference(idx)
        h = unit_rms(x).to(x.dtype)
        v = h.new_zeros((*h.shape[:-1], 3, h.shape[-1]))
        write = reference_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Write
            write = Write.apply
        cos_sin = self.cos[:, :idx.size(1)], self.sin[:, :idx.size(1)]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            q, c = self.residual_maps[2*i](h, v)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=idx.size(1), ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, v = write(h, v, force, c)
            q, c = self.residual_maps[2*i+1](h, v)
            h, v = write(h, v, layer.mlp(q), c)
        return h, None


model = ThreeVelocityChord
