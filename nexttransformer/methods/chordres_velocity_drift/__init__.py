"""Soft-force Chord with an independent velocity-to-position step at every sublayer."""
import torch
from torch import nn

from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU, SoftUpdateChord
from nexttransformer.methods.chordres_zero import frozen as frozen, unit_rms


def reference_write(h, v, force, controls, rho):
    dtype = h.dtype
    h, v, force = (x.to(controls.dtype) for x in (h, v, force))
    _, perp, par, beta, gp, gt = controls.unsqueeze(-1).unbind(-2)
    delta = force * (force.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()
    along = (delta * v).mean(-1, keepdim=True) / v.square().mean(-1, keepdim=True).clamp_min(1e-12)
    nxt = unit_rms(h + perp * delta + ((par - perp) * along) * v + rho * v)

    def tangent(x):
        return x - (x * nxt).mean(-1, keepdim=True) * nxt

    chord = nxt - h
    u, d = tangent(v), tangent(chord)
    parallel = (d * u).mean(-1, keepdim=True) / u.square().mean(-1, keepdim=True).clamp_min(1e-12)
    velocity = tangent(beta * v + gt * chord) + ((gp - gt) * parallel) * u
    return nxt.to(dtype), velocity.to(dtype)


class DriftWrite(nn.Module):
    def __init__(self):
        super().__init__()
        self.rho = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def reset_parameters(self):
        self.rho.zero_()

    def forward(self, h, v, force, controls):
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import VelocityDriftWrite
            return VelocityDriftWrite.apply(h, v, force, controls, self.rho)
        return reference_write(h, v, force, controls, self.rho)


class VelocityDriftChord(SoftUpdateChord):
    def __init__(self, config):
        super().__init__(config)
        for site in self.residual_maps:
            site.drift_write = DriftWrite()

    def _ordinary_hidden(self, idx):
        x = self._embed_reference(idx)
        h = unit_rms(x).to(x.dtype)
        v = torch.zeros_like(h)
        cos_sin = self.cos[:, :idx.size(1)], self.sin[:, :idx.size(1)]
        for i, layer in enumerate(self.transformer.h):
            attention_site = self.residual_maps[2*i]
            mlp_site = self.residual_maps[2*i+1]
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            query, controls = attention_site(h, v)
            force = layer.attn(query, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0],
                         tokens=idx.numel(), mixer="softmax", ve=ve is not None,
                         residual=self.config.method)
            h, v = attention_site.drift_write(h, v, force, controls)
            query, controls = mlp_site(h, v)
            h, v = mlp_site.drift_write(h, v, layer.mlp(query), controls)
        return h, None


model = VelocityDriftChord
