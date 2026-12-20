"""Flat with a minimum-change projection of each token's memory."""
import torch

from nexttransformer.methods.chordres_flat import FlatSite, flat_write
from nexttransformer.methods.chordres_update_soft_force import (
    FORCE_TAU, SoftUpdateChord, frozen as frozen, initial_state,
)


def project_memory(m, step):
    """Nearest memory satisfying dot(m_next, step) >= dot(step, step)."""
    energy = step.square().sum(-1, keepdim=True)
    overlap = (m * step).sum(-1, keepdim=True)
    safe = torch.where(energy > 0, energy, 1.)
    gain = torch.relu(1. - overlap / safe)
    # At rest m_next = step. For a zero step with nonzero memory, pass m through.
    gain = torch.where((energy > 0) | (m.square().sum(-1, keepdim=True) == 0), gain, 0.)
    return m + gain * step


def pa_write(h, m, force, controls):
    """Keep the pre-rounding Flat displacement for both writes."""
    z, memory = force.to(controls.dtype), m.to(controls.dtype)
    f = z * (z.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()
    along = (f * memory).mean(-1, keepdim=True) / memory.square().mean(-1, keepdim=True).clamp_min(1e-12)
    _, perp, parallel = controls.split(1, dim=-1)
    step = perp * f + ((parallel - perp) * along) * memory
    return (h.to(step.dtype) + step).to(h.dtype), project_memory(memory, step).to(m.dtype)


class PASite(FlatSite):
    def __init__(self, width, terminal):
        # Flat's final site already has precisely the three controls used here.
        super().__init__(width, terminal=True)


class FlatPA(SoftUpdateChord):
    site_class = PASite

    def _ordinary_hidden(self, idx):
        h, m = initial_state(self._embed_reference(idx), self.groups)
        write, last = pa_write, flat_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat.kernels import Write
            from nexttransformer.methods.chordres_flat_pa.kernels import PAWrite
            write, last = PAWrite.apply, Write.apply

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            q, controls = self.residual_maps[2 * i](h, m)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, m = write(h, m, force, controls)
            q, controls = self.residual_maps[2 * i + 1](h, m)
            update = last if i == depth - 1 else write
            h, m = update(h, m, layer.mlp(q), controls)
        return h, None


model = FlatPA
