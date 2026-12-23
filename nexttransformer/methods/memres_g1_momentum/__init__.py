"""Retention controls for the full-displacement Momentum ablation."""
import math

import torch
from torch import nn

from nexttransformer.methods.memres_d_beta75 import (
    MemResSite, _embedding_reset_by_shell, frozen as frozen, reference_read,
)
from nexttransformer.models.lm import ReferenceLM


class GateSite(nn.Module):
    """Project the lookahead, two step sizes, eta and only the active beta rows."""

    def __init__(self, width, rates, static_beta=False):
        super().__init__()
        self.rates = rates
        self.static_beta = static_beta
        rows = 4 if static_beta else 4 + len(rates)
        self.mu = nn.Parameter(torch.empty(1))
        self.steps = nn.Parameter(torch.empty(2))
        self.token_weight = nn.Parameter(torch.empty(rows, width))
        self.mix_scales = nn.Parameter(torch.empty(3))
        self.write_bias = nn.Parameter(torch.empty(1 + len(rates)))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.mu.zero_()
        self.steps.fill_(math.log(math.expm1(.05)))
        self.token_weight.zero_()
        self.mix_scales.fill_(.01)
        self.write_bias[0].zero_()
        self.write_bias[1:].copy_(self.write_bias.new_tensor([math.log(p / (1 - p)) for p in self.rates]))

    def forward(self, h, memory):
        # The shared read kernel applies sigmoid to slot 3. Put eta there and
        # retain one raw logit per beta for the grouped write.
        rows = self.token_weight.size(0)
        scale = torch.cat((self.mix_scales[:1], self.mix_scales[1:2].expand(2),
                           self.mix_scales[2:].expand(rows - 3)))
        weight = self.token_weight * scale[:, None]
        bias = torch.cat((self.mu, self.steps, self.write_bias[:rows - 3]))
        read = reference_read
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.memres_d_beta75.kernels import Read
            read = Read.apply
        q, c = read(h, memory, weight, bias)
        if self.static_beta:
            c = torch.cat((c, self.write_bias[1:].expand(*c.shape[:-1], -1)), -1)
        return q, c


def reference_write(h, memory, force, controls):
    f, m = force.to(controls.dtype), memory.to(controls.dtype)
    perp, par = controls[..., 1:3].split(1, -1)
    along = (f * m).mean(-1, keepdim=True) / m.square().mean(-1, keepdim=True).clamp_min(1e-12)
    step = perp * f + ((par - perp) * along) * m
    x = (h.to(step.dtype) + step).to(h.dtype)
    if controls.size(-1) == 3:
        return x, None
    eta = controls[..., 3:4]
    beta = controls[..., 4:].sigmoid()
    prior = m * beta.repeat_interleave(h.size(-1) // beta.size(-1), -1)
    return x, (prior + eta * step).to(memory.dtype)


class CompactMomentum(ReferenceLM):
    rates = (.75,)
    static_beta = False

    def __init__(self, config):
        super().__init__(config)
        if config.width % len(self.rates):
            raise ValueError("Memory groups must partition the channel dimension")
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _embedding_reset_by_shell
        self.residual_maps = nn.ModuleList(
            GateSite(config.width, self.rates, self.static_beta) for _ in range(2 * len(self.transformer.h) - 1)
        )
        self.residual_maps.append(MemResSite(config.width, terminal=True))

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
            h, memory = write(h, memory, force, controls)
            q, controls = self.residual_maps[2 * i + 1](h, memory)
            h, memory = write(h, memory, layer.mlp(q), controls)
        return h, None


model = CompactMomentum
