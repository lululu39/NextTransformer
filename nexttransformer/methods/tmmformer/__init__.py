"""TMMFormer residual substeps on the NextTransformer Dense backbone."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.chordres_update_soft_force import _embedding_reset_by_shell, frozen as frozen
from nexttransformer.models.lm import ReferenceLM


class LayerNorm(nn.LayerNorm):
    def forward(self, x):
        # The Dense shell uses BF16 activations without autocast and FP32 master weights.
        return F.layer_norm(x, self.normalized_shape, self.weight.to(x.dtype), None, self.eps)


class TripleMomentum(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.read_norm = LayerNorm(width, bias=False)
        self.velocity_norm = LayerNorm(width, bias=False)
        self.raw = nn.Parameter(torch.empty(4))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.raw.zero_()
        self.raw[3] = math.log(math.expm1(1.0))

    def forward(self, h, v, branch, *args):
        mu, beta = self.raw[:2].sigmoid().unbind()
        gamma, nu = F.softplus(self.raw[2:]).unbind()
        force = branch(self.read_norm(h + mu * v), *args)
        v = self.velocity_norm(beta * v + gamma * force)
        return h + nu * v, v


class TMMFormer(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _embedding_reset_by_shell
        # Register both independent tables with the native embedding optimizer.
        wte = self.transformer.wte
        wte.velocity_token = nn.Parameter(torch.empty_like(wte.weight))
        wte.velocity_position = nn.Parameter(torch.empty(config.sequence_len, config.width))
        self.residual_maps = nn.ModuleList(TripleMomentum(config.width) for _ in range(2 * config.n_layer))

    @torch.no_grad()
    def init_weights(self):
        super().init_weights()
        # Draw only after initializing the shared backbone with the paired seed.
        wte = self.transformer.wte
        nn.init.normal_(wte.velocity_token, std=0.02)
        nn.init.normal_(wte.velocity_position, std=0.02)

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        wte = self.transformer.wte
        length = idx.size(1)
        v = F.embedding(idx, wte.velocity_token) + wte.velocity_position[:length]
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            h, v = self.residual_maps[2 * i](h, v, layer.attn, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, v = self.residual_maps[2 * i + 1](h, v, layer.mlp)
        return h, None


model = TMMFormer
