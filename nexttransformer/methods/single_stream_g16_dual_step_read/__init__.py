"""One full-width projection for four independent gates in a single stream."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g16_dual_step import DualG16Step, frozen as frozen
from nexttransformer.models.backbone import norm
from nexttransformer.models.lm import FlexibleMLP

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


class ReadMLP(FlexibleMLP):
    """Same c_fc, ReLU-square and c_proj, with a single saved wide activation."""

    def forward(self, x):
        if x.is_cuda and x.dtype == torch.bfloat16 and self.training and torch.is_grad_enabled():
            from .replay import SquaredProjection
            return SquaredProjection.apply(self.c_fc(x), self.c_proj.weight)
        return super().forward(x)


def ffn(config, layer):
    return ReadMLP(config)


class _PendingWrite(NamedTuple):
    """Delay only the residual addition until the next site's projection is available."""
    h: torch.Tensor
    branch: torch.Tensor
    gates: torch.Tensor


class ReadStepGate(nn.Module):
    """Rows 0:16 beta, 16:32 eta, 32:48 mu, 48 scalar alpha."""

    def __init__(self, width, block):
        super().__init__()
        if width % GROUPS:
            raise ValueError("Read and write groups must partition the hidden width")
        self.weight = nn.Parameter(torch.empty(ROWS, width))
        self.bias = nn.Parameter(torch.empty(ROWS))
        self.scale = nn.Parameter(torch.empty(1))
        self.tensor_cores = False
        self.direct_bf16 = False
        self.fuse_boundaries = False
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.weight.zero_()
        self.bias.zero_()
        self.bias[:16].fill_(math.log(99.))
        self.bias[48] = math.log(.05 / 1.95)
        self.scale.fill_(.01)

    def forward(self, x, h=None, inv=None):
        if isinstance(x, _PendingWrite):
            from .kernels import Boundary
            return Boundary.apply(*x, self.weight, self.bias, self.scale)
        if x.is_cuda and x.dtype == torch.bfloat16 and x.size(-1) == 1536:
            from .kernels import ProjectRead
            return ProjectRead.apply(x, self.weight, self.bias, self.scale, h, inv,
                                     self.tensor_cores, self.direct_bf16)
        return reference_read(x, self.weight, self.bias, self.scale)

    def apply_branch(self, h, branch, *args, prepare_next=False):
        if isinstance(h, _PendingWrite):
            q, gates, h, inv = self(h)
            source = h
        elif isinstance(h, tuple):
            h, x, inv = h
            q, gates = self(x, h, inv)
            source = h
        else:
            inv = None
            source = norm(h)
            q, gates = self(source)
        if (self.training and torch.is_grad_enabled() and h.is_cuda
                and h.dtype == torch.bfloat16 and h.size(-1) == 1536):
            from .replay import replay_input
            with replay_input(q, source, inv, gates):
                out = branch(q, *args)
        else:
            out = branch(q, *args)
        if h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            from .kernels import BOUNDARY_ROWS, Write
            if prepare_next and self.fuse_boundaries:
                n = h.numel() // 1536
                if (n in BOUNDARY_ROWS and self.weight.dtype == torch.float32
                        and out.dtype == h.dtype and torch.cuda.get_device_capability(h.device) == (9, 0)
                        and h.data_ptr() % 8 == out.data_ptr() % 8 == 0):
                    return _PendingWrite(h.contiguous(), out.contiguous(), gates)
            return Write.apply(h, out, gates, True) if prepare_next else Write.apply(h, out, gates)
        return reference_write(h, out, gates)


class ReadStepG16(DualG16Step):
    make_gate = ReadStepGate

    def use_tensor_core_gates(self, enabled=True):
        """Opt into tensor-core accumulation of the 49-row map. Checkpoint keys stay unchanged."""
        for site in self.residual_maps:
            site.tensor_cores = enabled
            site.direct_bf16 = site.fuse_boundaries = False

    def use_bf16_gates(self, *, fuse_boundaries=True):
        """Opt into one BF16 product per gate dot, with optional Hopper boundary fusion."""
        for site in self.residual_maps:
            site.tensor_cores = False
            site.direct_bf16 = True
            site.fuse_boundaries = fuse_boundaries

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        dtype = h.dtype
        length = idx.size(1)
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            h = self.residual_maps[2 * i].apply_branch(h, layer.attn, ve, cos_sin, window, None, prepare_next=True)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h = self.residual_maps[2 * i + 1].apply_branch(h, layer.mlp, prepare_next=i + 1 < self.config.n_layer)
        return h, None


model = ReadStepG16
