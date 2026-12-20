"""Token-local Kalman updates for Flat's complementary displacement."""
import math

import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat import flat_write
from nexttransformer.methods.chordres_flat_complement_delta import KEY_REL_TOL_SQ
from nexttransformer.methods.chordres_flat_delta_erase import DeltaGateSite
from nexttransformer.methods.chordres_update_soft_force import (
    FORCE_TAU, SoftUpdateChord, frozen as frozen, initial_state,
)

# The final two raw controls predict positive process and observation variances.
# With beta=0.5 and p0=1 the prior is 1 and the first effective gain is 0.5.
R_FLOOR = 1.e-6
Q_OFFSET = math.log(math.expm1(.75))
R_OFFSET = math.log(math.expm1(1. - R_FLOOR))


def kalman_write(h, m, p, force, controls):
    """Predict the mean and variance, correct the mean, then project the posterior."""
    _, perp, par, beta, raw_q, raw_r = controls.split(1, dim=-1)
    z, memory = force.to(controls.dtype), m.to(controls.dtype)
    f = z * (z.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()
    along = (f * memory).mean(-1, keepdim=True) / memory.square().mean(-1, keepdim=True).clamp_min(1.e-12)
    step = perp * f + ((par - perp) * along) * memory
    hn = h.to(step.dtype) + step
    xx = hn.square().sum(-1, keepdim=True)
    u = step - ((step * hn).sum(-1, keepdim=True) / torch.where(xx > 0, xx, 1.)) * hn
    uu = u.square().sum(-1, keepdim=True)
    valid = uu > KEY_REL_TOL_SQ * step.square().sum(-1, keepdim=True)
    inv = torch.where(valid, uu, 1.).rsqrt()
    key = torch.where(valid, u * inv, 0.)
    value = torch.where(valid, uu * inv, 0.)

    b = beta * memory
    prior = beta.square() * p + F.softplus(raw_q + Q_OFFSET)
    noise = F.softplus(raw_r + R_OFFSET) + R_FLOOR
    # KDN information scale = key width. Only the posterior uses this
    # scaling. With no observation both states retain their predictions.
    if p.size(-1) == 1:
        info = valid.to(prior.dtype)
        projected = prior * info
    else:
        info = key.square() * h.size(-1)
        projected = (key.square() * prior).sum(-1, keepdim=True)
    error = value - (key * b).sum(-1, keepdim=True)
    mn = b + (error / (noise + projected)) * (prior * key)
    pn = prior * (noise / (noise + prior * info))
    return hn.to(h.dtype), mn.to(m.dtype), pn


class FlatKalman(SoftUpdateChord):
    site_class = DeltaGateSite
    diagonal = False

    def _ordinary_hidden(self, idx):
        h, m = initial_state(self._embed_reference(idx), self.groups)
        width = h.size(-1) if self.diagonal else 1
        p = torch.ones((*h.shape[:-1], width), device=h.device, dtype=torch.float32)
        write, last = kalman_write, flat_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat.kernels import Write
            from nexttransformer.methods.chordres_flat_kalman_iso.kernels import KalmanWrite
            write, last = KalmanWrite.apply, Write.apply

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            q, controls = self.residual_maps[2 * i](h, m)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, m, p = write(h, m, p, force, controls)
            q, controls = self.residual_maps[2 * i + 1](h, m)
            force = layer.mlp(q)
            if i == depth - 1:
                return last(h, m, force, controls)
            h, m, p = write(h, m, p, force, controls)


model = FlatKalman
