"""Four-band MemRes controls with additive memory writes."""
import torch

from nexttransformer.methods.memres_d_beta75 import (
    GROUPS, KEY_REL_TOL_SQ, MemResD, frozen as frozen,
)
from nexttransformer.methods.memres_d_four_band import init as init


def reference_write(h, memory, force, controls, complement=False):
    """Write the full step or its component orthogonal to the new position."""
    f, m = force.to(controls.dtype), memory.to(controls.dtype)
    perp, par = controls[..., 1:3].split(1, -1)
    along = (f * m).mean(-1, keepdim=True) / m.square().mean(-1, keepdim=True).clamp_min(1e-12)
    step = perp * f + ((par - perp) * along) * m
    x = h.to(step.dtype) + step
    if controls.size(-1) == 3:
        return x.to(h.dtype), None

    beta = torch.cat((controls[..., 3:4], controls[..., 5:].sigmoid()), -1)
    prior = beta.repeat_interleave(h.size(-1) // GROUPS, -1) * m
    eta = controls[..., 4:5].sigmoid()
    if complement:
        xx = x.square().sum(-1, keepdim=True)
        u = step - ((step * x).sum(-1, keepdim=True) / torch.where(xx > 0, xx, 1.)) * x
        valid = u.square().sum(-1, keepdim=True) > KEY_REL_TOL_SQ * step.square().sum(-1, keepdim=True)
        eta = torch.where(valid, eta, 0.)
        step = u
    return x.to(h.dtype), (prior + eta * step).to(memory.dtype)


class GroupMomentum(MemResD):
    complement = False

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        memory = torch.zeros_like(h)
        write = reference_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Write
            write = Write.apply

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            q, controls = self.residual_maps[2 * i](h, memory)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, memory = write(h, memory, force, controls, self.complement)
            q, controls = self.residual_maps[2 * i + 1](h, memory)
            h, memory = write(h, memory, layer.mlp(q), controls, self.complement)
        return h, None


model = GroupMomentum
