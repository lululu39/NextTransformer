"""One full-width projection for four independent gates in a single stream."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g16_dual_step import DualG16Step, frozen as frozen
from nexttransformer.models.backbone import norm

GROUPS = 16
ROWS = 3 * GROUPS + 1


def grouped(gate, value):
    return (gate[..., None] * value.unflatten(-1, (GROUPS, -1))).flatten(-2)


def reference_read(x, weight, bias, scale):
    z = F.linear(x.to(weight.dtype), weight)
    z = torch.cat((z[..., :-1], z[..., -1:] * scale), -1) + bias
    gates = torch.cat((z[..., :16].sigmoid(), 2 * z[..., 16:].sigmoid()), -1)
    return grouped(gates[..., 32:48], x).to(x.dtype), gates


def reference_write(h, branch, gates):
    beta, eta, _, alpha = gates.split((16, 16, 16, 1), -1)
    return (grouped(beta, h) + grouped(eta, alpha * branch)).to(h.dtype)


class ReadStepGate(nn.Module):
    """Rows 0:16 beta, 16:32 eta, 32:48 mu, 48 scalar alpha."""

    def __init__(self, width, block):
        super().__init__()
        if width % GROUPS:
            raise ValueError("Read and write groups must partition the hidden width")
        self.weight = nn.Parameter(torch.empty(ROWS, width))
        self.bias = nn.Parameter(torch.empty(ROWS))
        self.scale = nn.Parameter(torch.empty(1))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.weight.zero_()
        self.bias.zero_()
        self.bias[:16].fill_(math.log(99.))
        self.bias[48] = math.log(.05 / 1.95)
        self.scale.fill_(.01)

    def forward(self, x):
        if x.is_cuda and x.dtype == torch.bfloat16 and x.size(-1) == 1536:
            from .kernels import ProjectRead
            return ProjectRead.apply(x, self.weight, self.bias, self.scale)
        return reference_read(x, self.weight, self.bias, self.scale)

    def apply_branch(self, h, branch, *args):
        q, gates = self(norm(h))
        out = branch(q, *args)
        if h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            from .kernels import Write
            return Write.apply(h, out, gates)
        return reference_write(h, out, gates)


class ReadStepG16(DualG16Step):
    make_gate = ReadStepGate

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        length = idx.size(1)
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            h = self.residual_maps[2 * i].apply_branch(h, layer.attn, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h = self.residual_maps[2 * i + 1].apply_branch(h, layer.mlp)
        return h, None


model = ReadStepG16
