"""Four disjoint channel groups, each with the default six-control spherical Chord."""

import math

import torch
from torch import nn

from nexttransformer.methods.chordres_honly_mhc_mix import token_reference_read
from nexttransformer.methods.chordres_update_soft_force import token_reference_write
from nexttransformer.methods.chordres_zero import ChordRes, frozen as frozen, unit_rms

GROUPS = 4


class GroupedSite(nn.Module):
    def __init__(self, width, terminal):
        super().__init__()
        if width % GROUPS:
            raise ValueError(
                "Four-channel-group Chord requires width divisible by four"
            )
        count = 3 if terminal else 6
        self.token_weight = nn.Parameter(torch.empty(GROUPS, count, width // GROUPS))
        self.bias = nn.Parameter(torch.empty(GROUPS, count))
        self.mix_scales = nn.Parameter(torch.empty(GROUPS, 2 if terminal else 3))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.token_weight.zero_()
        self.bias.zero_()
        self.bias[:, 1:3].fill_(math.log(math.expm1(0.05)))
        self.bias[:, 4:].fill_(0.5)
        self.mix_scales.fill_(0.01)

    def forward(self, h, v):
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import GroupedRead

            return GroupedRead.apply(
                h, v, self.token_weight, self.bias, self.mix_scales
            )
        reads, controls = [], []
        for i, (position, velocity) in enumerate(zip(h.unbind(-2), v.unbind(-2))):
            b = self.bias[i]
            terminal = b.numel() == 3
            q, c = token_reference_read(
                position,
                velocity,
                self.token_weight[i],
                b[:1],
                b[1:3],
                None if terminal else b[3:4],
                None if terminal else b[4:6],
                self.mix_scales[i],
            )
            reads.append(q)
            controls.append(c)
        return torch.stack(reads, -2), torch.stack(controls, -2)


class FourGroupChord(ChordRes):
    def __init__(self, config):
        super().__init__(config)
        sites = 2 * config.n_layer
        self.residual_maps = nn.ModuleList(
            GroupedSite(config.width, i == sites - 1) for i in range(sites)
        )

    def _ordinary_hidden(self, idx):
        x = self._embed_reference(idx)
        h = unit_rms(x.unflatten(-1, (GROUPS, x.size(-1) // GROUPS))).to(x.dtype)
        v = torch.zeros_like(h)
        write = token_reference_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_update_soft_force.kernels import (
                SoftUpdateWrite,
            )

            write = SoftUpdateWrite.apply

        cos_sin = self.cos[:, : idx.size(1)], self.sin[:, : idx.size(1)]
        for i, layer in enumerate(self.transformer.h):
            ve = (
                self.value_embeds[str(i)](idx).to(x.dtype)
                if str(i) in self.value_embeds
                else None
            )
            window = self._window(i, self.config.n_layer)
            q, controls = self.residual_maps[2 * i](h, v)
            force = layer.attn(q.flatten(-2), ve, cos_sin, window, None)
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
            h, v = write(h, v, force.reshape_as(h), controls)
            q, controls = self.residual_maps[2 * i + 1](h, v)
            force = layer.mlp(q.flatten(-2))
            h, v = write(h, v, force.reshape_as(h), controls)
        return h.flatten(-2), None


model = FourGroupChord
