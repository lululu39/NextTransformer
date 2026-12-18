"""Flat Chord without velocity. Keep the h-only step controller and soft force."""
import torch
from torch.nn import functional as F

from nexttransformer.methods.chordres_position_only import PositionSite, gate, soft_force
from nexttransformer.methods.chordres_update_soft_force import SoftUpdateChord, frozen as frozen, unit_rms
from nexttransformer.models.backbone import norm


class FlatStep(PositionSite):
    def forward(self, h):
        weight = self.token_weight * self.mix_scales
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Read
            return Read.apply(h, weight, self.steps)
        # Keep the same FP32 normalization, BF16 cast and pre-norm as Flat at v=0.
        q = norm(unit_rms(h.to(weight.dtype)).to(h.dtype))
        return q, F.softplus(gate(h, weight, self.steps))


def reference_write(h, force, alpha):
    return (h.to(alpha.dtype) + alpha * soft_force(force.to(alpha.dtype))).to(h.dtype)


class FlatNoVelocity(SoftUpdateChord):
    site_class = FlatStep

    def _ordinary_hidden(self, idx):
        x = self._embed_reference(idx)
        h = unit_rms(x).to(x.dtype)
        write = reference_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Write
            write = Write.apply
        cos_sin = self.cos[:, :idx.size(1)], self.sin[:, :idx.size(1)]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            q, alpha = self.residual_maps[2 * i](h)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=idx.size(1), ve=ve is not None, mixer="softmax", residual=self.config.method)
            h = write(h, force, alpha)
            q, alpha = self.residual_maps[2 * i + 1](h)
            h = write(h, layer.mlp(q), alpha)
        return h, None


model = FlatNoVelocity
