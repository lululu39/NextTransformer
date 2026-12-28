"""Single-stream residual with 64 aligned, independently learned gate pairs."""
import math

import torch
from torch.nn import functional as F

from nexttransformer.methods.single_stream_forgetting import (
    ForgetGate, SingleStreamForgetting, frozen as frozen,
)
from nexttransformer.models.backbone import norm

GROUPS = 64


def reference_update(h, q, branch, weight, bias, next_norm=True):
    dtype = torch.promote_types(q.dtype, torch.float32)
    gates = F.linear(q.to(dtype), weight.to(dtype), bias.to(dtype)).sigmoid()
    beta, write = gates.chunk(2, dim=-1)
    alpha = 2 * write
    skip = beta.unsqueeze(-1) * h.unflatten(-1, (beta.size(-1), -1))
    update = alpha.unsqueeze(-1) * branch.unflatten(-1, (beta.size(-1), -1))
    y = (skip + update).flatten(-2).to(h.dtype)
    return y, (beta.detach(), alpha.detach()), norm(y) if next_norm else None


class GroupGate(ForgetGate):
    def __init__(self, width, block, groups=GROUPS):
        if width % groups:
            raise ValueError("The hidden width must be divisible by the group count")
        self.groups = groups
        super().__init__(width, outputs=2 * groups)

    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        self.bias[self.groups:].zero_()

    def forward(self, h, q, branch, next_norm=True):
        if h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536 and self.groups in (32, 64):
            from .kernels import WriteNorm
            y, gates, normalized = WriteNorm.apply(h, q, branch, self.weight, self.bias, next_norm)
            return y, gates.split(self.groups, -1), normalized
        return reference_update(h, q, branch, self.weight, self.bias, next_norm)


class DualG64(SingleStreamForgetting):
    group_count = GROUPS

    def __init__(self, config):
        # The framework's tiny debug model is only 48 channels wide.
        self.groups = math.gcd(config.width, self.group_count) if config.scale == "debug" else self.group_count
        super().__init__(config)

    def make_gate(self, width, block):
        return GroupGate(width, block, self.groups)

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        length = idx.size(1)
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        q = norm(h)
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            h, _, q = self.residual_maps[2 * i](h, q, layer.attn(q, ve, cos_sin, window, None))
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            # ReferenceLM owns the final readout and its RMSNorm.
            h, _, q = self.residual_maps[2 * i + 1](h, q, layer.mlp(q), i + 1 < self.config.n_layer)
        return h, None


model = DualG64
