"""Exponential position steps with parallel transport of the updated tangent velocity."""
import torch

from nexttransformer.methods.chordres_update_soft_force import (
    FORCE_TAU, GATE_EPS, SoftUpdateChord, frozen as frozen, initial_state,
)


def rotation_coefficients(x):
    """cos, sinc and (cos - 1) / x at angle sqrt(x), including the zero-step VJP."""
    small = x < 1e-2
    angle = x.clamp_min(1e-2).sqrt()
    cos = torch.where(small, 1 + x * (-.5 + x * (1/24 - x/720)), angle.cos())
    sinc = torch.where(small, 1 + x * (-1/6 + x * (1/120 - x/5040)), angle.sin() / angle)
    cosc = torch.where(small, -.5 + x * (1/24 + x * (-1/720 + x/40320)),
                       (cos - 1) / x.clamp_min(1e-2))
    return cos, sinc, cosc


def reference_write(h, v, force, controls, explicit_angle=False, theta_affine=None):
    def dot(a, b):
        return (a * b).mean(-1, keepdim=True)

    dtype = h.dtype
    h, v, force = (t.to(controls.dtype) for t in (h, v, force))
    _, first, second, beta, gp, gt = controls.unsqueeze(-1).unbind(-2)
    if theta_affine is not None:
        # The other five controls come from the read. Keep the projection on
        # the raw branch output separate from Soft Force on the tangent.
        inv = (dot(force, force) + GATE_EPS).rsqrt()
        score = (force * theta_affine[:-1]).sum(-1, keepdim=True) * inv
        first = torch.nn.functional.softplus(theta_affine[-1] + score)
    # The explicit angle uses the same Soft Force denominator once, after
    # directional weighting and projection, so a zero branch stays at rest.
    if explicit_angle:
        # expm1(softplus(kappa)) = exp(kappa). Reuse the fused Chord read.
        f, perp, gain = force, 1., second.exp() - 2.
    else:
        f = force * (dot(force, force) + FORCE_TAU**2).rsqrt()
        perp, gain = first, second - first
    along = dot(f, v) / dot(v, v).clamp_min(1e-12)
    update = perp * f + (gain * along) * v

    # Correct storage drift in the source frame.
    base = h * dot(h, h).clamp_min(1e-12).rsqrt()
    tangent = update - dot(update, base) * base
    if explicit_angle:
        tangent = tangent * (first * (dot(tangent, tangent) + FORCE_TAU**2).rsqrt())
    w = v - dot(v, base) * base
    cos, sinc, cosc = rotation_coefficients(dot(tangent, tangent))
    nxt = cos * base + sinc * tangent

    # Split the arc displacement at the start, then rotate the memory with the
    # same plane rotation. No division by the step length or endpoint bisector.
    parallel = dot(tangent, w) / dot(w, w).clamp_min(1e-12)
    memory = (beta + (gp - gt) * parallel) * w + gt * tangent
    velocity = memory + dot(memory, tangent) * (cosc * tangent - sinc * base)
    return nxt.to(dtype), velocity.to(dtype)


class ArcChord(SoftUpdateChord):
    explicit_angle = False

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
            q, controls, *affine = self.residual_maps[2 * i](h, v)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=idx.size(1), ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, v = write(h, v, force, controls, self.explicit_angle, *affine)
            q, controls, *affine = self.residual_maps[2 * i + 1](h, v)
            h, v = write(h, v, layer.mlp(q), controls, self.explicit_angle, *affine)
        return h, None


model = ArcChord
