"""Spherical controls for the two write origins and the velocity-first comparison."""
import torch

from nexttransformer.methods.chordres_position_only import soft_force
from nexttransformer.methods.chordres_update_soft_force import (
    ChordSite, SoftUpdateChord, frozen as frozen, initial_state, unit_rms,
)


class StepSite(ChordSite):
    def __init__(self, width, terminal):
        # Only the original read and step controls are needed at every site.
        super().__init__(width, terminal=True)


def reference_write(h, v, force, controls, anchor=None, velocity_first=False):
    dtype = h.dtype
    h, v, z = (x.to(controls.dtype) for x in (h, v, force))
    f = soft_force(z)
    _, perp, par, beta, gamma, _ = controls.unsqueeze(-1).unbind(-2)
    if velocity_first:
        # UnsplitSite ties both alpha rows and both gamma rows.
        memory = beta * v + gamma * f
        nxt = unit_rms(h + perp * memory)
    else:
        origin = h if anchor is None else anchor.to(controls.dtype)
        along = (f * v).mean(-1, keepdim=True) / v.square().mean(-1, keepdim=True).clamp_min(1e-12)
        nxt = unit_rms(origin + perp * f + ((par - perp) * along) * v)
        # For both origins, displacement starts at the previous stored position.
        memory = nxt - h
    velocity = memory - (memory * nxt).mean(-1, keepdim=True) * nxt
    return nxt.to(dtype), velocity.to(dtype)


class StepMemoryChord(SoftUpdateChord):
    site_class = StepSite
    anchor = False
    velocity_first = False

    def _ordinary_hidden(self, idx):
        x = self._embed_reference(idx)
        h, v = initial_state(x, 1)
        cos_sin = self.cos[:, :idx.size(1)], self.sin[:, :idx.size(1)]
        write = reference_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Write
            write = Write.apply
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            q, controls = self.residual_maps[2 * i](h, v)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=idx.size(1), ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, v = write(h, v, force, controls, q if self.anchor else None, self.velocity_first)
            q, controls = self.residual_maps[2 * i + 1](h, v)
            h, v = write(h, v, layer.mlp(q), controls, q if self.anchor else None, self.velocity_first)
        return h, None


model = StepMemoryChord
