"""Full-channel MemRes-D SingleNorm with one learned decay speed per group."""
import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat_complement_delta import KEY_REL_TOL_SQ, delta_write
from nexttransformer.methods.chordres_flat_group16_single_norm import (
    FlatGroup16SingleNorm, SingleNormSite, frozen as frozen,
)
from nexttransformer.methods.chordres_update_soft_force import GATE_EPS, initial_state
from nexttransformer.models.linear import init_gdn_gate


@torch.no_grad()
def init(model):
    # Draw after the native weights so their seed stream matches the controls.
    for site in model.residual_maps[:-1]:
        dt_bias = torch.empty_like(site.log_decay)
        init_gdn_gate(site.log_decay, dt_bias)
        site.write_bias[0].copy_(dt_bias[0])
        site.write_bias[2:].copy_(dt_bias[1:])  # slot 1 is the unchanged Delta rate


class DecaySite(SingleNormSite):
    def __init__(self, width, terminal):
        super().__init__(width, terminal)
        if not terminal:
            self.log_decay = nn.Parameter(torch.zeros(16))

    def forward(self, h, m):
        if not hasattr(self, "log_decay"):
            return (*super().forward(h, m), h, m)
        scales = self.mix_scales
        w = self.token_weight * torch.cat((scales[:1], scales[1:2].expand(2), scales[2:].expand(17)))[:, None]
        bias = torch.cat((self.mu, self.steps, self.write_bias))
        if h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            from .kernels import Read
            return Read.apply(h, m, w, bias, self.log_decay)

        x = h.to(w.dtype)
        z = F.linear(x, w) * (x.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt() + bias
        dt = F.softplus(torch.cat((z[..., 3:4], z[..., 5:]), -1))
        log_beta = -self.log_decay.exp() * dt
        controls = torch.cat((z[..., :1], F.softplus(z[..., 1:3]), log_beta[..., :1],
                              z[..., 4:5], log_beta[..., 1:]), -1)
        q = self._branch_input(x + z[..., :1] * m.to(x.dtype), h.dtype)
        return q, controls, h, m


def reference_write(h, m, force, controls):
    if controls.size(-1) == 3:
        return delta_write(h, m, force, controls, softnorm=False)
    memory = m.to(controls.dtype)
    f = force.to(controls.dtype)
    perp, par = controls[..., 1:3].split(1, dim=-1)
    along = (f * memory).mean(-1, keepdim=True) / memory.square().mean(-1, keepdim=True).clamp_min(1.e-12)
    step = perp * f + ((par - perp) * along) * memory
    x = h.to(step.dtype) + step
    xx = x.square().sum(-1, keepdim=True)
    u = step - ((step * x).sum(-1, keepdim=True) / torch.where(xx > 0, xx, 1.)) * x
    beta = torch.cat((controls[..., 3:4], controls[..., 5:]), -1).exp()
    prior = (memory.unflatten(-1, (16, -1)) * beta.unsqueeze(-1)).flatten(-2)
    uu = u.square().sum(-1, keepdim=True)
    valid = uu > KEY_REL_TOL_SQ * step.square().sum(-1, keepdim=True)
    pred = (u * prior).sum(-1, keepdim=True) / torch.where(valid, uu, 1.)
    gain = torch.where(valid, controls[..., 4:5].sigmoid() * (1. - pred), 0.)
    return x.to(h.dtype), (prior + gain * u).to(m.dtype)


class MemResGDN(FlatGroup16SingleNorm):
    site_class = DecaySite

    def _ordinary_hidden(self, idx):
        h, m = initial_state(self._embed_reference(idx), self.groups)
        write = last = reference_write
        if h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            from nexttransformer.methods.chordres_flat_complement_delta.kernels import DeltaWrite
            from .kernels import Write
            write = Write.apply

            def last(h, m, z, c):
                return DeltaWrite.apply(h, m, z, c, False, False, False)

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            q, c, h, m = self.residual_maps[2 * i](h, m)
            z = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", method=self.config.method)
            h, m = write(h, m, z, c)
            q, c, h, m = self.residual_maps[2 * i + 1](h, m)
            z = layer.mlp(q)
            if i == depth - 1:
                return last(h, m, z, c)
            h, m = write(h, m, z, c)
        return h, None


model = MemResGDN
