"""Three spherical trajectories routed by a shared tangent velocity."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU
from nexttransformer.methods.chordres_zero import ChordRes, frozen as frozen, unit_rms


def route_reference(bank, velocity, read_bias, write_weight):
    dtype = write_weight.dtype
    h = bank.to(dtype)
    v = velocity.to(dtype)
    scores = (h * v.unsqueeze(-2)).sum(-1) * (h.shape[-1] ** -0.5) + read_bias
    weights = scores.softmax(-1)
    # Express the affine combination around the first operand to exactly retain
    # coincident states. Its derivative is symmetric in the three trajectories.
    mixed = h[..., 0, :] + (
        weights[..., 1:, None] * (h[..., 1:, :] - h[..., :1, :])
    ).sum(-2)
    gate_inv = (h.square().mean(-1) + 1e-6).rsqrt()
    gates = (h * write_weight).sum(-1) * gate_inv
    return unit_rms(mixed).to(bank.dtype), gates


def controls(z, gate, bias, post_bias, scales):
    raw = z[..., :2] * scales[0] + bias[:2]
    pivot = raw.detach().clamp_min(0)
    alpha = pivot + ((-pivot).exp() + (raw - pivot).exp()).log()
    post = 2 * (gate * scales[1] + post_bias).sigmoid()
    if bias.numel() == 2:
        return torch.cat((alpha, post), -1)
    beta = (z[..., 2:3] * scales[2] + bias[2:3]).sigmoid()
    gains = z[..., 3:5] * scales[2] + bias[3:5]
    return torch.cat((alpha, post, beta, gains), -1)


def write_reference(bank, velocity, force, c):
    dtype = bank.dtype
    h, v, f = (t.to(c.dtype) for t in (bank, velocity, force))
    delta = f * (f.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()

    def along(x, axis):
        return axis * (
            (x * axis).mean(-1, keepdim=True)
            / axis.square().mean(-1, keepdim=True).clamp_min(1e-12)
        )

    step = c[..., :1] * delta + (c[..., 1:2] - c[..., :1]) * along(delta, v)
    n = unit_rms(h + c[..., 2:5, None] * step.unsqueeze(-2))
    if c.size(-1) == 5:
        return n.to(dtype), None
    old_center = unit_rms(h.mean(-2))
    center = unit_rms(n.mean(-2))

    def tangent(x):
        return x - (x * center).mean(-1, keepdim=True) * center

    u, d = tangent(v), tangent(center - old_center)
    nv = c[..., 5:6] * u + c[..., 7:8] * d + (c[..., 6:7] - c[..., 7:8]) * along(d, u)
    return n.to(dtype), nv.to(dtype)


class TrajectorySite(nn.Module):
    def __init__(self, width, index, terminal):
        super().__init__()
        self.index = index
        k = 2 if terminal else 5
        self.token_weight = nn.Parameter(torch.empty(k, width))
        self.bias = nn.Parameter(torch.empty(k))
        self.write_weight = nn.Parameter(torch.empty(3, width))
        self.write_bias = nn.Parameter(torch.empty(3))
        self.read_bias = nn.Parameter(torch.empty(3))
        self.mix_scales = nn.Parameter(torch.empty(2 if terminal else 3))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.token_weight.zero_()
        self.write_weight.zero_()
        self.read_bias.zero_()
        self.read_bias[self.index % 3] = 1
        self.write_bias.zero_()  # 2 sigmoid(0) = 1
        self.bias.zero_()
        self.bias[:2].fill_(math.log(math.expm1(0.05)))
        self.bias[3:].fill_(0.5)
        self.mix_scales.fill_(0.01)

    def forward(self, bank, velocity):
        if bank.is_cuda and bank.dtype == torch.bfloat16:
            from .kernels import Route, effective_controls
            from nexttransformer.methods.chordres_three_velocity.kernels import (
                GateProjection,
            )

            read, gate = Route.apply(bank, velocity, self.read_bias, self.write_weight)
            z = GateProjection.apply(read, self.token_weight)
            return read, effective_controls(
                z, gate, self.bias, self.write_bias, self.mix_scales
            )
        read, gate = route_reference(bank, velocity, self.read_bias, self.write_weight)
        x = read.to(self.token_weight.dtype)
        z = (
            F.linear(x, self.token_weight)
            * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        )
        return read, controls(z, gate, self.bias, self.write_bias, self.mix_scales)


class ThreePositionChord(ChordRes):
    def __init__(self, config):
        super().__init__(config)
        sites = 2 * config.n_layer
        self.residual_maps = nn.ModuleList(
            TrajectorySite(config.width, i, i == sites - 1) for i in range(sites)
        )

    def _ordinary_hidden(self, idx):
        x = self._embed_reference(idx)
        h = unit_rms(x).to(x.dtype)
        bank = h.unsqueeze(-2).expand(*h.shape[:-1], 3, h.size(-1)).contiguous()
        velocity = torch.zeros_like(h)
        write = write_reference
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Write

            write = Write.apply
        cos_sin = self.cos[:, : idx.size(1)], self.sin[:, : idx.size(1)]
        for i, layer in enumerate(self.transformer.h):
            ve = (
                self.value_embeds[str(i)](idx).to(x.dtype)
                if str(i) in self.value_embeds
                else None
            )
            window = self._window(i, self.config.n_layer)
            q, c = self.residual_maps[2 * i](bank, velocity)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record(
                "block",
                physical=i,
                virtual=i,
                window=window[0],
                tokens=idx.numel(),
                sequence_len=idx.size(1),
                ve=ve is not None,
                mixer="softmax",
                residual=self.config.method,
            )
            bank, velocity = write(bank, velocity, force, c)
            q, c = self.residual_maps[2 * i + 1](bank, velocity)
            bank, velocity = write(bank, velocity, layer.mlp(q), c)
        # The native LM head applies the final RMS normalization.
        return bank.mean(-2), None


model = ThreePositionChord
