"""Remove a learned fraction of Flat memory parallel to the new position."""
import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.chordres_flat import FlatSite, flat_write
from nexttransformer.methods.chordres_update_soft_force import (
    GATE_EPS, SoftUpdateChord, frozen as frozen, initial_state, unit_rms,
)
from nexttransformer.models.backbone import norm


class ComplementSite(FlatSite):
    def __init__(self, width, terminal):
        super().__init__(width, terminal)
        if not terminal:
            self.token_weight = nn.Parameter(torch.zeros(7, width))
            self.projection_bias = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        if hasattr(self, "projection_bias"):
            self.projection_bias.zero_()

    def forward(self, h, m):
        if self.beta is None:
            return super().forward(h, m)
        # Row 7 carries the logit. The fused write applies its sigmoid.
        scales = torch.cat((self.mix_scales[:1], self.mix_scales[1:2].expand(2), self.mix_scales[2:].expand(4)))
        weight = self.token_weight * scales[:, None]
        bias = torch.cat((self.mu, self.steps, self.beta, self.velocity_gains, self.projection_bias))
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat.kernels import Read
            return Read.apply(h, m, weight, bias)
        x = h.to(weight.dtype)
        z = F.linear(x, weight) * (x.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt() + bias
        controls = torch.cat((z[..., :1], F.softplus(z[..., 1:3]), z[..., 3:4].sigmoid(), z[..., 4:]), -1)
        q = unit_rms(x + z[..., :1] * m.to(z.dtype))
        return norm(q.to(h.dtype)), controls


def complement_write(h, m, force, controls, increment_only=False):
    """Use Flat's FP32 position and memory before rounding either state."""
    dtype = controls.dtype
    # Zero only the retention term inside the projection, not the memory
    # used as the axis for Flat's two directional splits.
    coeffs = controls[..., :6]
    if increment_only:
        beta = coeffs[..., 3:4]
        coeffs = torch.cat((coeffs[..., :3], torch.zeros_like(beta), coeffs[..., 4:]), -1)
    hn, candidate = flat_write(h.to(dtype), m.to(dtype), force, coeffs)
    norm2 = hn.square().sum(-1, keepdim=True)
    overlap = (hn * candidate).sum(-1, keepdim=True)
    ratio = overlap / torch.where(norm2 > 0, norm2, 1.)
    mn = candidate - (controls[..., 6:7].sigmoid() * ratio) * hn
    if increment_only:
        mn = beta * m.to(dtype) + mn
    return hn.to(h.dtype), mn.to(m.dtype)


class FlatComplement(SoftUpdateChord):
    site_class = ComplementSite
    increment_only = False

    def _ordinary_hidden(self, idx):
        h, m = initial_state(self._embed_reference(idx), self.groups)
        write, last = complement_write, flat_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_flat.kernels import Write
            from nexttransformer.methods.chordres_flat_complement.kernels import ComplementWrite
            write, last = ComplementWrite.apply, Write.apply

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            q, controls = self.residual_maps[2 * i](h, m)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, m = write(h, m, force, controls, self.increment_only)
            q, controls = self.residual_maps[2 * i + 1](h, m)
            force = layer.mlp(q)
            if i == depth - 1:
                return last(h, m, force, controls)
            h, m = write(h, m, force, controls, self.increment_only)


model = FlatComplement
