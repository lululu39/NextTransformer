"""Single-direction Delta Read with a token-local exponential average of branch inputs."""

import math

import torch
from torch import nn

from nexttransformer.methods.memres_g16_momentum import GATE_EPS, _embedding_reset_by_shell, frozen as frozen
from nexttransformer.methods.single_stream_g16_dual_step_read import ffn as ffn
from nexttransformer.models.lm import ReferenceLM


class ScalarGate(nn.Linear):
    """Do not consume any of the native backbone's initialization random draws."""

    def __init__(self, width, initial_bias):
        self.initial_bias = initial_bias
        super().__init__(2 * width, 1)

    @torch.no_grad()
    def reset_parameters(self):
        self.weight.zero_()
        self.bias.fill_(self.initial_bias)


class ReadEMA(nn.Module):
    def __init__(self, width, first=False):
        super().__init__()
        self.first = first
        self.lambda_gate = ScalarGate(width, 0.)
        self.beta_gate = ScalarGate(width, math.log(3.))

    def reset_parameters(self):
        self.lambda_gate.reset_parameters()
        self.beta_gate.reset_parameters()

    def reference(self, h, m, residual=None):
        # Delaying the preceding residual addition lets CUDA fuse it with this read.
        if residual is not None:
            h = h + residual
        x, v = h.to(self.lambda_gate.weight.dtype), m.to(self.lambda_gate.weight.dtype)
        h2 = x.square().mean(-1, True)
        norm_h = x * (h2 + GATE_EPS).rsqrt()
        lam = self.lambda_gate(torch.cat((norm_h, v), -1)).sigmoid()
        if self.first:
            u, u2 = x, h2
        else:
            coeff = (x * v).sum(-1, True) / (v.square().sum(-1, True) + GATE_EPS)
            u = x - lam * coeff * v
            u2 = u.square().mean(-1, True)
        q = (u * u2.clamp_min(1.e-12).rsqrt()).to(h.dtype)
        read = q.to(v.dtype)
        beta = self.beta_gate(torch.cat((read, v), -1)).sigmoid()
        new_m = q if self.first else (beta * v + (1 - beta) * read).to(m.dtype)
        return h, new_m, q, torch.cat((lam, beta), -1)

    def forward(self, h, m, residual=None):
        if h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            from .kernels import FusedReadEMA
            return FusedReadEMA.apply(h, m, residual, self.lambda_gate.weight, self.lambda_gate.bias,
                                      self.beta_gate.weight, self.beta_gate.bias, self.first)
        return self.reference(h, m, residual)


class DeltaReadG1EMA(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _embedding_reset_by_shell
        self.residual_maps = nn.ModuleList(
            ReadEMA(config.width, first=i == 0) for i in range(2 * config.n_layer)
        )

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        m = torch.zeros_like(h)
        residual = None
        length = idx.size(1)
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            h, m, q, _ = self.residual_maps[2 * i](h, m, residual)
            residual = layer.attn(q, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, m, q, _ = self.residual_maps[2 * i + 1](h, m, residual)
            residual = layer.mlp(q)
        return h + residual, None


model = DeltaReadG1EMA
