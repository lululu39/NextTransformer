"""Arc changes only the position write of the six-control soft-force Chord."""
import torch

from nexttransformer.methods.chordres_update_soft_force import (
    FORCE_TAU, SoftUpdateChord, frozen as frozen, initial_state,
)


def rotate(h, update):
    """Exponential map in unit-RMS coordinates, with a smooth limit at zero."""
    radius = h.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    base = h / radius
    tangent = update - (update * base).mean(-1, keepdim=True) * base
    x = tangent.square().mean(-1, keepdim=True)
    # The inactive branch must also have finite derivatives at the zero-init point.
    angle = x.clamp_min(1e-2).sqrt()
    cos = torch.where(x < 1e-2, 1 + x * (-.5 + x * (1/24 - x/720)), angle.cos())
    sinc = torch.where(x < 1e-2, 1 + x * (-1/6 + x * (1/120 - x/5040)), angle.sin() / angle)
    nxt = cos * base + sinc * tangent
    # P_nxt(nxt - h) = radius * (cos * nxt - base). This form avoids
    # subtracting nearly equal FP32 numbers when the step is tiny.
    chord = radius * sinc * (cos * tangent - (x * sinc) * base)
    return nxt, chord


def reference_write(h, v, force, controls):
    dtype = h.dtype
    h, v, force = (t.to(controls.dtype) for t in (h, v, force))
    _, perp, par, beta, gp, gt = controls.unsqueeze(-1).unbind(-2)
    f = force * (force.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()
    along = (f * v).mean(-1, keepdim=True) / v.square().mean(-1, keepdim=True).clamp_min(1e-12)
    nxt, d = rotate(h, perp * f + ((par - perp) * along) * v)

    u = v - (v * nxt).mean(-1, keepdim=True) * nxt
    parallel = (u * d).mean(-1, keepdim=True) / u.square().mean(-1, keepdim=True).clamp_min(1e-12)
    velocity = (beta + (gp - gt) * parallel) * u + gt * d
    return nxt.to(dtype), velocity.to(dtype)


class ArcChord(SoftUpdateChord):
    def _ordinary_hidden(self, idx):
        x = self._embed_reference(idx)
        h, v = initial_state(x, 1)
        write = reference_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import ArcWrite
            write = ArcWrite.apply
        cos_sin = self.cos[:, :idx.size(1)], self.sin[:, :idx.size(1)]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            q, controls = self.residual_maps[2 * i](h, v)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=idx.size(1), ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, v = write(h, v, force, controls)
            q, controls = self.residual_maps[2 * i + 1](h, v)
            h, v = write(h, v, layer.mlp(q), controls)
        return h, None


model = ArcChord
