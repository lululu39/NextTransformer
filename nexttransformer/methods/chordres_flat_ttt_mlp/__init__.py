"""One D-vector of token-local MLP weights, trained on realized branch steps."""
import torch

from nexttransformer.methods.chordres_flat import flat_write
from nexttransformer.methods.chordres_flat_aligned import AlignedSite
from nexttransformer.methods.chordres_update_soft_force import (
    FORCE_TAU, GATE_EPS, SoftUpdateChord, frozen as frozen, initial_state,
)

GROUP = 128  # 16 examples of width 8, two 8 x 8 weight matrices
LOSS_DIVISOR = GROUP  # half mean squared error per group


def features(h, memory):
    dtype = torch.promote_types(h.dtype, torch.float32)
    x = h.to(dtype)
    x = x * (x.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt()
    x = x.unflatten(-1, (-1, 16, 8))
    a, b = memory.to(dtype).unflatten(-1, (-1, 16, 8)).split(8, dim=-2)
    t = x + x @ a
    s = t.sigmoid()
    return x, b, t, s


def predict(h, memory):
    _, b, t, s = features(h, memory)
    return ((t * s) @ b).reshape_as(h).to(h.dtype)


def ttt_write(h, memory, p, force, controls):
    _, perp, par, beta, logit = controls.split(1, dim=-1)
    z, axis = force.to(controls.dtype), p.to(controls.dtype)
    f = z * (z.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()
    along = (f * axis).mean(-1, keepdim=True) / axis.square().mean(-1, keepdim=True).clamp_min(1.e-12)
    step = perp * f + ((par - perp) * along) * axis
    x, b, t, s = features(h, memory)
    hidden, slope = t * s, s * (1. + t * (1. - s))
    # Treat U as the inner target. The outer loss differentiates through U,
    # the prediction and this explicit gradient, including the SiLU derivative.
    error = (axis - step).reshape_as(x)
    ga = x.mT @ ((error @ b.mT) * slope)
    gb = hidden.mT @ error
    gradient = torch.cat((ga, gb), dim=-2).reshape_as(memory)
    updated = beta * memory.to(beta.dtype) - (logit.sigmoid() / LOSS_DIVISOR) * gradient
    return (h.to(step.dtype) + step).to(h.dtype), updated.to(memory.dtype)


class FlatTTT(SoftUpdateChord):
    site_class = AlignedSite

    def _ordinary_hidden(self, idx):
        h, memory = initial_state(self._embed_reference(idx), self.groups)
        read, write, last = predict, ttt_write, flat_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat.kernels import Write
            from nexttransformer.methods.chordres_flat_ttt_mlp.kernels import Predict, Update
            read, write, last = Predict.apply, Update.apply, Write.apply

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            p = read(h, memory)
            q, controls = self.residual_maps[2 * i](h, p)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, memory = write(h, memory, p, force, controls)
            p = read(h, memory)
            q, controls = self.residual_maps[2 * i + 1](h, p)
            force = layer.mlp(q)
            if i == depth - 1:
                return last(h, p, force, controls)
            h, memory = write(h, memory, p, force, controls)


model = FlatTTT
