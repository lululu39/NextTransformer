"""Exp lookahead and a force-conditioned target angle, with the Arc-angle state layout."""
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_arc import rotation_coefficients
from nexttransformer.methods.chordres_arc_angle import AngleArc, AngleSite, frozen as frozen
from nexttransformer.methods.chordres_update_soft_force import GATE_EPS, unit_rms
from nexttransformer.models.backbone import norm


def reference_read(h, v, weight, mu, steps, beta, gains, scales):
    position, velocity = h.to(weight.dtype), v.to(weight.dtype)
    gate = position * (position.square().mean(-1, True) + GATE_EPS).rsqrt()
    advance = mu + scales[0] * F.linear(gate, weight[:1])
    kappa = steps[1] + scales[1] * F.linear(gate, weight[2:3])
    # Row 1 is reserved for the force projection, evaluated inside the write.
    affine = torch.cat((scales[1] * weight[1], steps[:1]))
    controls = [advance, torch.zeros_like(advance), F.softplus(kappa)]
    if beta is None:
        controls.append(torch.full_like(advance, .5).expand(*advance.shape[:-1], 3))
    else:
        z = scales[2] * F.linear(gate, weight[3:])
        controls.extend(((beta + z[..., :1]).sigmoid(), gains + z[..., 1:]))

    base = unit_rms(position)
    tangent = velocity - (base * velocity).mean(-1, True) * base
    offset = advance * tangent
    cos, sinc, _ = rotation_coefficients(offset.square().mean(-1, True))
    query = norm((cos * base + sinc * offset).to(h.dtype))
    return query, torch.cat(controls, -1), affine


class ExpSite(AngleSite):
    def forward(self, h, v):
        args = (h, v, self.token_weight, self.mu, self.steps, self.beta,
                self.velocity_gains, self.mix_scales)
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import ExpRead
            return ExpRead.apply(*args)
        return reference_read(*args)


class ExpForceArc(AngleArc):
    site_class = ExpSite


model = ExpForceArc
