"""Full Chord with unconstrained position and velocity between sublayers."""
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_update_soft_force import (
    FORCE_TAU, GATE_EPS, ChordSite, SoftUpdateChord, frozen as frozen, initial_state, unit_rms,
)
from nexttransformer.models.backbone import norm


class FlatSite(ChordSite):
    single_read_norm = False

    def _branch_input(self, raw, dtype):
        # Older runs apply backbone RMSNorm again after rounding the lookahead.
        q = unit_rms(raw).to(dtype)
        return q if self.single_read_norm else norm(q)

    def forward(self, h, v):
        bias = [self.mu, self.steps]
        scales = [self.mix_scales[:1], self.mix_scales[1:2].expand(2)]
        if self.beta is not None:
            bias.extend((self.beta, self.velocity_gains))
            scales.append(self.mix_scales[2:].expand(3))
        weight = self.token_weight * torch.cat(scales)[:, None]
        bias = torch.cat(bias)
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat.kernels import Read
            return Read.apply(h, v, weight, bias, self.single_read_norm)
        x = h.to(weight.dtype)
        inv = (x.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt()
        z = F.linear(x, weight) * inv + bias
        mu = z[..., :1]
        controls = [mu, F.softplus(z[..., 1:3])]
        if self.beta is not None:
            controls.extend((z[..., 3:4].sigmoid(), z[..., 4:6]))
        # Only normalize the branch input. The unit-sphere shortcut is invalid here.
        q = self._branch_input(x + mu * v.to(z.dtype), h.dtype)
        return q, torch.cat(controls, -1)


def flat_write(h, v, force, controls):
    z = force.to(controls.dtype)
    f = z * (z.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()
    velocity = v.to(controls.dtype)
    denom = velocity.square().mean(-1, keepdim=True).clamp_min(1e-12)

    def split(x, perp, par):
        along = (x * velocity).mean(-1, keepdim=True) / denom
        return perp * x + ((par - perp) * along) * velocity

    step = split(f, controls[..., 1:2], controls[..., 2:3])
    nxt = h.to(controls.dtype) + step
    if controls.size(-1) == 3:  # Final MLP does not write a velocity.
        return nxt.to(h.dtype), None
    write = split(step, controls[..., 5:6], controls[..., 4:5])
    return nxt.to(h.dtype), (controls[..., 3:4] * velocity + write).to(v.dtype)


class FlatChord(SoftUpdateChord):
    site_class = FlatSite

    def _ordinary_hidden(self, idx):
        h, v = initial_state(self._embed_reference(idx), self.groups)
        write = flat_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat.kernels import Write
            write = Write.apply
        cos_sin = self.cos[:, :idx.size(1)], self.sin[:, :idx.size(1)]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            q, controls = self.residual_maps[2 * i](h, v)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=idx.size(1), ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, v = write(h, v, force, controls)
            q, controls = self.residual_maps[2 * i + 1](h, v)
            h, v = write(h, v, layer.mlp(q), controls)
        return h, None


model = FlatChord
