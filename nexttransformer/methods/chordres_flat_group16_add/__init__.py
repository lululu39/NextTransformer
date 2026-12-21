"""Group16 controls for additive writes and state-dependent retention."""
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat import flat_write
from nexttransformer.methods.chordres_flat_complement_delta import KEY_REL_TOL_SQ
from nexttransformer.methods.chordres_flat_delta_group16 import GroupSite
from nexttransformer.methods.chordres_update_soft_force import (
    FORCE_TAU, SoftUpdateChord, frozen as frozen, initial_state,
)


def group_write(h, m, force, controls, state_weight=None):
    """Use the complementary displacement before either state is rounded."""
    # Flat Read applies sigmoid to row 3. Use it for eta so all 16 beta
    # logits remain available until the optional state terms have been added.
    perp, par, eta = controls[..., 1:4].split(1, dim=-1)
    logits = controls[..., 4:]
    z, memory = force.to(controls.dtype), m.to(controls.dtype)
    f = z * (z.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()
    along = (f * memory).mean(-1, keepdim=True) / memory.square().mean(-1, keepdim=True).clamp_min(1.e-12)
    step = perp * f + ((par - perp) * along) * memory
    hn = h.to(step.dtype) + step
    xx = hn.square().sum(-1, keepdim=True)
    u = step - ((step * hn).sum(-1, keepdim=True) / torch.where(xx > 0, xx, 1.)) * hn

    uu = u.square().sum(-1, keepdim=True)
    valid = uu > KEY_REL_TOL_SQ * step.square().sum(-1, keepdim=True)
    if state_weight is not None:
        wm, wu = state_weight.chunk(2, dim=0)
        logits = logits + F.linear(memory, wm) + F.linear(u, wu)
    prior = (memory.unflatten(-1, (16, -1)) * logits.sigmoid().unsqueeze(-1)).flatten(-2)
    gain = torch.where(valid, eta, 0.)
    if state_weight is not None:
        prediction = (u * prior).sum(-1, keepdim=True) / torch.where(valid, uu, 1.)
        gain = gain * (1. - prediction)
    return hn.to(h.dtype), (prior + gain * u).to(m.dtype)


class Group16Add(SoftUpdateChord):
    site_class = GroupSite

    def _ordinary_hidden(self, idx):
        h, m = initial_state(self._embed_reference(idx), self.groups)
        write, last = group_write, flat_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat.kernels import Write
            from nexttransformer.methods.chordres_flat_group16_add.kernels import GroupWrite
            write, last = GroupWrite.apply, Write.apply

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            attn, mlp = self.residual_maps[2 * i], self.residual_maps[2 * i + 1]
            q, controls = attn(h, m)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, m = write(h, m, force, controls, self.gate_weight(attn))
            q, controls = mlp(h, m)
            force = layer.mlp(q)
            if i == depth - 1:
                return last(h, m, force, controls)
            h, m = write(h, m, force, controls, self.gate_weight(mlp))

    @staticmethod
    def gate_weight(site):
        return None


model = Group16Add
