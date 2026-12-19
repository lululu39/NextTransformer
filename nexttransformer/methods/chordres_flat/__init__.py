"""Full Chord with unconstrained position and velocity between sublayers."""
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_position_only import PositionOnlyChord, gate, soft_force
from nexttransformer.methods.chordres_update_soft_force import ChordSite, frozen as frozen, unit_rms
from nexttransformer.models.backbone import norm


class FlatSite(ChordSite):
    def forward(self, h, v):
        bias = [self.mu, self.steps]
        scales = [self.mix_scales[:1], self.mix_scales[1:2].expand(2)]
        if self.beta is not None:
            bias.extend((self.beta, self.velocity_gains))
            scales.append(self.mix_scales[2:].expand(3))
        weight = self.token_weight * torch.cat(scales)[:, None]
        bias = torch.cat(bias)
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_position_only.kernels import Read
            return Read.apply(h, v, weight, bias)
        z = gate(h, weight, bias)
        mu = z[..., :1]
        controls = [mu, F.softplus(z[..., 1:3])]
        if self.beta is not None:
            controls.extend((z[..., 3:4].sigmoid(), z[..., 4:6]))
        # Only normalize the branch input. The unit-sphere shortcut is invalid here.
        q = unit_rms(h.to(z.dtype) + mu * v.to(z.dtype))
        return norm(q.to(h.dtype)), torch.cat(controls, -1)


def flat_write(h, v, force, controls, normalize_position=False):
    f = soft_force(force.to(controls.dtype))
    velocity = v.to(controls.dtype)
    denom = velocity.square().mean(-1, keepdim=True).clamp_min(1e-12)

    def split(x, perp, par):
        along = (x * velocity).mean(-1, keepdim=True) / denom
        return perp * x + ((par - perp) * along) * velocity

    step = split(f, controls[..., 1:2], controls[..., 2:3])
    nxt = h.to(controls.dtype) + step
    if normalize_position:
        nxt = unit_rms(nxt)
    # Both arms write the original update, including its radial component.
    if controls.size(-1) == 3:  # Final MLP does not write a velocity.
        return nxt.to(h.dtype), None
    write = split(step, controls[..., 5:6], controls[..., 4:5])
    return nxt.to(h.dtype), (controls[..., 3:4] * velocity + write).to(v.dtype)


class FlatChord(PositionOnlyChord):
    site_class = FlatSite
    has_velocity = True
    normalize_position = False
    reference_write = staticmethod(flat_write)


model = FlatChord
