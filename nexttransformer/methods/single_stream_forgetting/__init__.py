"""One token-dependent scalar on the skip path of each Pre-Norm sublayer."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.models.backbone import norm
from nexttransformer.models.lm import ReferenceLM

frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def reference_update(h, q, branch, weight, bias):
    dtype = torch.promote_types(q.dtype, torch.float32)
    beta = F.linear(q.to(dtype), weight.to(dtype), bias.to(dtype)).sigmoid()
    return (beta * h + branch).to(h.dtype), beta.detach()


class ForgetGate(nn.Module):
    def __init__(self, width, outputs=1):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(outputs, width))
        self.bias = nn.Parameter(torch.empty(outputs))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.weight.zero_()
        self.bias.fill_(math.log(99.0))

    def forward(self, h, q, branch):
        update = reference_update
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import GatedAdd
            update = GatedAdd.apply
        # The second return exposes the actual FP32 gate to validation hooks.
        return update(h, q, branch, self.weight, self.bias)


def _shell_initializes_embeddings():
    """The native shell initializes embeddings once, after the plugin reset pass."""


class SingleStreamForgetting(ReferenceLM):
    @staticmethod
    def make_gate(width, block):
        return ForgetGate(width)

    def __init__(self, config):
        super().__init__(config)
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _shell_initializes_embeddings
        self.residual_maps = nn.ModuleList(self.make_gate(config.width, i // 2) for i in range(2 * config.n_layer))

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        length = idx.size(1)
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            q = norm(h)
            h, _ = self.residual_maps[2 * i](h, q, layer.attn(q, ve, cos_sin, window, None))
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            q = norm(h)
            h, _ = self.residual_maps[2 * i + 1](h, q, layer.mlp(q))
        return h, None


model = SingleStreamForgetting
