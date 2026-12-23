"""Single-stream Delta ablations. Only the G16 variant decays the carried hidden state."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.memres_d_beta75 import (
    GATE_EPS, GROUPS, KEY_REL_TOL_SQ, _embedding_reset_by_shell, frozen as frozen,
)
from nexttransformer.models.lm import ReferenceLM


def reference_write(h, force, gates):
    """Edit h directly. The trial point h + force only defines the complementary direction."""
    x, step = h.to(gates.dtype), force.to(gates.dtype)
    eta = gates[..., :1]
    prior = x
    if gates.size(-1) > 1:
        prior = x * gates[..., 1:].repeat_interleave(x.size(-1) // GROUPS, dim=-1)
    trial = x + step
    tt = trial.square().sum(-1, keepdim=True)
    u = step - trial * ((step * trial).sum(-1, keepdim=True) / torch.where(tt > 0, tt, 1.))
    uu = u.square().sum(-1, keepdim=True)
    valid = uu > KEY_REL_TOL_SQ * step.square().sum(-1, keepdim=True)
    projection = (prior * u).sum(-1, keepdim=True) / torch.where(valid, uu, 1.)
    # At the native zero init, the projection is zero. Keep the direct write
    # differentiable: this is the only path from the branch to the next state.
    gain = eta * (1. - torch.where(valid, projection, 0.))
    return (prior + gain * u).to(h.dtype)


class SingleSite(nn.Module):
    def __init__(self, width, forget):
        super().__init__()
        if width % GROUPS:
            raise ValueError("Expected 16 equal channel groups")
        count = 1 + GROUPS if forget else 1
        self.token_weight = nn.Parameter(torch.empty(count, width))
        self.write_bias = nn.Parameter(torch.empty(count))
        self.mix_scales = nn.Parameter(torch.empty(1))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.token_weight.zero_()
        self.mix_scales.fill_(.01)
        self.write_bias[0].zero_()
        if self.write_bias.numel() > 1:
            rates = (.2, .4, .6, .8)
            logits = [math.log(p / (1. - p)) for p in rates for _ in range(4)]
            self.write_bias[1:].copy_(self.write_bias.new_tensor(logits))

    def forward(self, h):
        x = h.to(self.token_weight.dtype)
        rms2 = x.square().mean(-1, keepdim=True)
        q = x * rms2.clamp_min(1e-12).rsqrt()
        z = F.linear(x, self.token_weight * self.mix_scales)
        gates = (z * (rms2 + GATE_EPS).rsqrt() + self.write_bias).sigmoid()
        return q.to(h.dtype), gates


class SingleStream(ReferenceLM):
    forget = False

    def __init__(self, config):
        super().__init__(config)
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _embedding_reset_by_shell
        self.residual_maps = nn.ModuleList(
            SingleSite(config.width, self.forget) for _ in range(2 * len(self.transformer.h))
        )

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        write = reference_write
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Write
            write = Write.apply

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            q, gates = self.residual_maps[2 * i](h)
            force = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h = write(h, force, gates)
            q, gates = self.residual_maps[2 * i + 1](h)
            h = write(h, layer.mlp(q), gates)
        return h, None


model = SingleStream
