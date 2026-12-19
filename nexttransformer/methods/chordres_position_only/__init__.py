"""C removes B's sole velocity read. Chord-flat shares the same Dense traversal."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.chordres_update_soft_force import (
    FORCE_TAU, GATE_EPS, SoftUpdateChord, frozen as frozen, unit_rms,
)
from nexttransformer.models.backbone import norm


def gate(h, weight, bias):
    x = h.to(weight.dtype)
    inv = (x.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt()
    return F.linear(x, weight) * inv + bias


def soft_force(z):
    return z * (z.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()


class PositionSite(nn.Module):
    def __init__(self, width, terminal):
        super().__init__()
        self.steps = nn.Parameter(torch.empty(1))
        self.token_weight = nn.Parameter(torch.empty(1, width))
        self.mix_scales = nn.Parameter(torch.empty(1))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.steps.fill_(math.log(math.expm1(0.05)))
        self.token_weight.zero_()
        self.mix_scales.fill_(0.01)

    def forward(self, h, v):
        weight = self.token_weight * self.mix_scales
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Read
            return Read.apply(h, None, weight, self.steps)
        return norm(h), F.softplus(gate(h, weight, self.steps))


def position_write(h, v, force, controls, normalize_position=True):
    f = soft_force(force.to(controls.dtype))
    nxt = h.to(controls.dtype) + controls * f
    if normalize_position:
        nxt = unit_rms(nxt)
    return nxt.to(h.dtype), None


class PositionOnlyChord(SoftUpdateChord):
    site_class = PositionSite
    has_velocity = False
    normalize_position = True
    reference_write = staticmethod(position_write)

    def _ordinary_hidden(self, idx):
        x = self._embed_reference(idx)
        h = unit_rms(x).to(x.dtype)
        v = torch.zeros_like(h) if self.has_velocity else None
        write = self.reference_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Write
            write = Write.apply
        cos_sin = self.cos[:, :idx.size(1)], self.sin[:, :idx.size(1)]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            q, controls = self.residual_maps[2 * i](h, v)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=idx.size(1), ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, v = write(h, v, force, controls, self.normalize_position)
            q, controls = self.residual_maps[2 * i + 1](h, v)
            h, v = write(h, v, layer.mlp(q), controls, self.normalize_position)
        return h, None


model = PositionOnlyChord
