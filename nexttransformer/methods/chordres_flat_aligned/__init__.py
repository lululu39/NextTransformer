"""Flat position updates with a local memory correction orthogonal to the branch read."""
import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat import FlatSite, flat_write
from nexttransformer.methods.chordres_update_soft_force import (
    FORCE_TAU, GATE_EPS, SoftUpdateChord, frozen as frozen, initial_state, unit_rms,
)
from nexttransformer.models.backbone import norm


class AlignedSite(FlatSite):
    def __init__(self, width, terminal):
        # Start with Flat's three shared controls and add the two write logits.
        super().__init__(width, terminal=True)
        if not terminal:
            self.write_bias = nn.Parameter(torch.zeros(2))
            self.token_weight = nn.Parameter(torch.zeros(5, width))
            self.mix_scales = nn.Parameter(torch.full((3,), .01))

    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        if hasattr(self, "write_bias"):
            self.write_bias.zero_()

    def forward(self, h, m):
        if not hasattr(self, "write_bias"):
            return super().forward(h, m)
        scales = torch.cat((self.mix_scales[:1], self.mix_scales[1:2].expand(2), self.mix_scales[2:].expand(2)))
        weight = self.token_weight * scales[:, None]
        bias = torch.cat((self.mu, self.steps, self.write_bias))
        # Flat's read applies sigmoid to beta. The write applies it to eta.
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat.kernels import Read
            return Read.apply(h, m, weight, bias)
        x = h.to(weight.dtype)
        z = F.linear(x, weight) * (x.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt() + bias
        controls = torch.cat((z[..., :1], F.softplus(z[..., 1:3]), z[..., 3:4].sigmoid(), z[..., 4:]), -1)
        q = unit_rms(x + z[..., :1] * m.to(z.dtype))
        return norm(q.to(h.dtype)), controls


def aligned_write(h, m, force, controls, q):
    """Correct the retained memory only in the subspace visible to the normalized read."""
    z, memory, read = (x.to(controls.dtype) for x in (force, m, q))
    _, perp, par, beta, logit = controls.split(1, dim=-1)
    f = z * (z.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()
    along = (f * memory).mean(-1, keepdim=True) / memory.square().mean(-1, keepdim=True).clamp_min(1e-12)
    step = perp * f + ((par - perp) * along) * memory
    retained = beta * memory
    delta = step - retained
    norm2 = read.square().sum(-1, keepdim=True)
    ratio = (delta * read).sum(-1, keepdim=True) / torch.where(norm2 > 0, norm2, 1.)
    mn = retained + logit.sigmoid() * (delta - ratio * read)
    return (h.to(step.dtype) + step).to(h.dtype), mn.to(m.dtype)


class FlatAligned(SoftUpdateChord):
    site_class = AlignedSite

    def _ordinary_hidden(self, idx):
        h, m = initial_state(self._embed_reference(idx), self.groups)
        write, last = aligned_write, flat_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat.kernels import Write
            from nexttransformer.methods.chordres_flat_aligned.kernels import AlignedWrite
            write, last = AlignedWrite.apply, Write.apply

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            q, controls = self.residual_maps[2 * i](h, m)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, m = write(h, m, force, controls, q)
            q, controls = self.residual_maps[2 * i + 1](h, m)
            force = layer.mlp(q)
            if i == depth - 1:
                return last(h, m, force, controls)
            h, m = write(h, m, force, controls, q)


model = FlatAligned
