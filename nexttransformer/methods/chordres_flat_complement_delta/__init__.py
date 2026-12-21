"""Update one token-local memory along the part of the step orthogonal to h_next."""
import torch

from nexttransformer.methods.chordres_flat import flat_write
from nexttransformer.methods.chordres_flat_aligned import AlignedSite
from nexttransformer.methods.chordres_update_soft_force import (
    FORCE_TAU, SoftUpdateChord, frozen as frozen, initial_state,
)

# A collinear step can leave an FP32 roundoff residual. Do not turn it into a unit key.
KEY_REL_TOL_SQ = 1.e-12


def delta_write(h, m, force, controls, feedback=False, raw_step=False, softnorm=True):
    """Solve the scalar prediction problem without forming the normalized key."""
    z, memory = force.to(controls.dtype), m.to(controls.dtype)
    if controls.size(-1) == 3:
        _, perp, par = controls.split(1, dim=-1)
    else:
        # The original five rows stay in place. Extra rows are either the
        # independent write logit or the remaining 15 retention logits.
        _, perp, par, beta, logit = controls[..., :5].split(1, dim=-1)
        if controls.size(-1) == 20:
            beta = torch.cat((beta, controls[..., 5:].sigmoid()), -1)
            beta = beta.unsqueeze(-1).expand(*beta.shape, h.size(-1) // 16).reshape_as(h)
    f = z * (z.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt() if softnorm else z
    along = (f * memory).mean(-1, keepdim=True) / memory.square().mean(-1, keepdim=True).clamp_min(1.e-12)
    step = perp * f + ((par - perp) * along) * memory
    hn = h.to(step.dtype) + step
    if controls.size(-1) == 3:
        return hn.to(h.dtype), None
    if raw_step:
        u = step
    else:
        xx = hn.square().sum(-1, keepdim=True)
        u = step - ((step * hn).sum(-1, keepdim=True) / torch.where(xx > 0, xx, 1.)) * hn

    # (||u|| - <u/||u||, prior>) u/||u|| = (1 - <u, prior>/<u, u>) u
    prior = beta * memory
    uu = u.square().sum(-1, keepdim=True)
    valid = uu > 0 if raw_step else uu > KEY_REL_TOL_SQ * step.square().sum(-1, keepdim=True)
    if feedback:
        energy = prior.square()
        metric = 1. / (1. + energy / (energy.mean(-1, keepdim=True) + 1.e-12))
        direction = metric * u
        denom = (u * direction).sum(-1, keepdim=True)
        error = uu - (u * prior).sum(-1, keepdim=True)
        gain = torch.where(valid, logit.sigmoid() * error / torch.where(valid, denom, 1.), 0.)
        return hn.to(h.dtype), (prior + gain * direction).to(m.dtype)
    pred = (u * prior).sum(-1, keepdim=True) / torch.where(valid, uu, 1.)
    erase = logit.sigmoid()
    if controls.size(-1) == 6:
        gain = erase * (1. - pred) + (controls[..., 5:6].sigmoid() - erase)
    else:
        gain = erase * (1. - pred)
    gain = torch.where(valid, gain, 0.)
    return hn.to(h.dtype), (prior + gain * u).to(m.dtype)


class FlatComplementDelta(SoftUpdateChord):
    site_class = AlignedSite
    copy_position = False
    feedback = False
    raw_step = False
    softnorm = True

    def _ordinary_hidden(self, idx):
        x = self._embed_reference(idx)
        if self.copy_position:
            from nexttransformer.methods.chordres_update_soft_force import unit_rms
            h = m = unit_rms(x).to(x.dtype)
        else:
            h, m = initial_state(x, self.groups)
        write, last = delta_write, flat_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat.kernels import Write
            from nexttransformer.methods.chordres_flat_complement_delta.kernels import DeltaWrite
            write, last = DeltaWrite.apply, Write.apply

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            q, controls = self.residual_maps[2 * i](h, m)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, m = write(h, m, force, controls, self.feedback, self.raw_step, self.softnorm)
            q, controls = self.residual_maps[2 * i + 1](h, m)
            force = layer.mlp(q)
            if i == depth - 1:
                if self.softnorm:
                    return last(h, m, force, controls)
                return write(h, m, force, controls, False, False, False)
            h, m = write(h, m, force, controls, self.feedback, self.raw_step, self.softnorm)


model = FlatComplementDelta
