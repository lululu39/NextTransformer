"""Use the shared lookahead read as the origin of the Chord position correction."""
import torch
from torch import nn

from nexttransformer.methods.chordres_update_soft_force import FORCE_TAU, SoftUpdateChord
from nexttransformer.methods.chordres_zero import frozen as frozen, unit_rms


def reference_write(h, v, force, controls, anchor):
    dtype = h.dtype
    h, v, force, anchor = (x.to(controls.dtype) for x in (h, v, force, anchor))
    _, perp, par, beta, gp, gt = controls.unsqueeze(-1).unbind(-2)
    delta = force * (force.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()
    along = (delta * v).mean(-1, keepdim=True) / v.square().mean(-1, keepdim=True).clamp_min(1e-12)
    nxt = unit_rms(anchor + perp * delta + ((par - perp) * along) * v)

    def tangent(x):
        return x - (x * nxt).mean(-1, keepdim=True) * nxt

    chord = nxt - h
    u, d = tangent(v), tangent(chord)
    parallel = (d * u).mean(-1, keepdim=True) / u.square().mean(-1, keepdim=True).clamp_min(1e-12)
    velocity = tangent(beta * v + gt * chord) + ((gp - gt) * parallel) * u
    return nxt.to(dtype), velocity.to(dtype)


class PositionWrite(nn.Module):
    def forward(self, h, v, force, controls, anchor):
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import LookaheadAnchorWrite
            return LookaheadAnchorWrite.apply(h, v, force, controls, anchor)
        return reference_write(h, v, force, controls, anchor)


class LookaheadAnchorChord(SoftUpdateChord):
    def __init__(self, config):
        super().__init__(config)
        self.position_write = PositionWrite()

    def _ordinary_hidden(self, idx):
        x = self._embed_reference(idx)
        h = unit_rms(x).to(x.dtype)
        v = torch.zeros_like(h)
        cos_sin = self.cos[:, :idx.size(1)], self.sin[:, :idx.size(1)]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            p, controls = self.residual_maps[2*i](h, v)
            force = layer.attn(p, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0],
                         tokens=idx.numel(), mixer="softmax", ve=ve is not None,
                         residual=self.config.method)
            h, v = self.position_write(h, v, force, controls, p)
            p, controls = self.residual_maps[2*i+1](h, v)
            h, v = self.position_write(h, v, layer.mlp(p), controls, p)
        return h, None


model = LookaheadAnchorChord
