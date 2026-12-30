"""One residual stream. Only the retained history rotates across groups."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.single_stream_g16_dual_step_read import ffn as ffn, frozen as frozen
from nexttransformer.methods.single_stream_forgetting import _shell_initializes_embeddings
from nexttransformer.models.backbone import norm
from nexttransformer.models.lm import ReferenceLM


def check(config):
    g = config.option("groups")
    if g not in (4, 8, 16) or config.width % g:
        raise ValueError("Use 4, 8 or 16 equal-width channel groups")


def delta_reference(a):
    """Batched Gauss-Jordan solve using operations covered by the reference ledger.

    The symmetric part of every leading block of I-S is I. Thus its leading
    principal minors are nonzero and these small systems need no pivoting.
    """
    g = a.size(-1)
    eye = torch.eye(g, dtype=a.dtype, device=a.device)
    s = a - a.transpose(-1, -2)
    aug = torch.cat((eye - s, 2 * s), -1)
    for i in range(g):
        col = aug[..., i:i+1]
        pivot = aug[..., i:i+1, :] / col[..., i:i+1, :]
        aug = aug - (col - eye[:, i:i+1]) * pivot
    return aug[..., g:]


def cayley_delta(a):
    s = a - a.transpose(-1, -2)
    eye = torch.eye(s.size(-1), dtype=s.dtype, device=s.device)
    return torch.linalg.solve_ex(eye - s, 2 * s, check_errors=False).result.contiguous()


class _CayleyGradient(torch.autograd.Function):
    """Reuse a detached FP32 solve, with a fresh graph on every accumulation round."""
    @staticmethod
    def forward(ctx, a, delta):
        ctx.save_for_backward(delta)
        return delta

    @staticmethod
    def backward(ctx, grad):
        delta, = ctx.saved_tensors
        # (I-S)^-1 = (I+Q)/2. Use FP32 also when TF32 is enabled for the trunk.
        t = (delta + 2 * torch.eye(delta.size(-1), device=delta.device, dtype=delta.dtype)).transpose(1, 2)
        left = (t.unsqueeze(-1) * grad.unsqueeze(1)).sum(2)
        ds = .5 * (left.unsqueeze(-1) * t.unsqueeze(1)).sum(2)
        return ds - ds.transpose(1, 2), None


def reference_read(x, weight, bias, scales):
    g = (weight.size(0) - 1) // 3
    scale = torch.cat((scales[:3].repeat_interleave(g), scales[3:]))
    z = F.linear(x.to(weight.dtype), weight) * scale + bias
    gates = torch.cat((z[..., :g].sigmoid(), 2 * z[..., g:].sigmoid()), -1)
    mu = gates[..., 2*g:3*g]
    q = (mu[..., None] * x.unflatten(-1, (g, -1))).flatten(-2)
    return q.to(x.dtype), gates


def reference_write(h, branch, gates, delta):
    g = delta.size(-1)
    beta, eta, _, alpha = gates.split((g, g, g, 1), -1)
    kept = h.unflatten(-1, (g, -1)) * beta[..., None]
    mixed = kept + delta @ kept
    update = (alpha * branch).unflatten(-1, (g, -1)) * eta[..., None]
    return (mixed + update).flatten(-2).to(h.dtype)


class Gate(nn.Module):
    def __init__(self, width, groups):
        super().__init__()
        self.groups = groups
        self.weight = nn.Parameter(torch.empty(3 * groups + 1, width))
        self.bias = nn.Parameter(torch.empty(3 * groups + 1))
        self.scales = nn.Parameter(torch.empty(4))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.weight.zero_()
        self.bias.zero_()
        self.bias[:self.groups].fill_(math.log(99.))
        self.bias[-1] = math.log(.05 / 1.95)
        self.scales.fill_(.01)

    def forward(self, x, h=None, inv=None):
        if x.is_cuda and x.dtype == torch.bfloat16 and x.size(-1) == 1536:
            from .kernels import Project
            return Project.apply(x, self.weight, self.bias, self.scales, h, inv)
        return reference_read(x, self.weight, self.bias, self.scales)

    def apply_branch(self, h, delta, branch, *args):
        if h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            h = h.contiguous()
            # Use the backbone's fused RMSNorm and retain only its inverse statistic.
            x, inv = torch.ops.aten._fused_rms_norm(h, [1536], None, None)
            q, gates = self(x, h, inv)
        else:
            q, gates = self(norm(h))
        f = branch(q, *args)
        if h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            from .kernels import Mix
            return Mix.apply(h, f, gates, delta)
        return reference_write(h, f, gates, delta)


class ResidualMaps(nn.ModuleList):
    """The first axis of A indexes independent attention and MLP matrices."""

    def __init__(self, width, groups, count):
        super().__init__(Gate(width, groups) for _ in range(count))
        self.A = nn.Parameter(torch.zeros(count, groups, groups, dtype=torch.float32))
        self._cache = None

    @torch.no_grad()
    def reset_parameters(self):
        self.A.zero_()
        self._cache = None

    def deltas(self):
        """Reuse one batched solve until A changes; the FP32 master parameter owns all slices."""
        a = self.A
        if not a.is_cuda:
            return delta_reference(a)
        key = (id(a), a.data_ptr(), a._version, a.device)
        if self._cache is None or self._cache[0] != key:
            with torch.inference_mode(False), torch.no_grad():
                self._cache = key, cayley_delta(a.detach())
        return _CayleyGradient.apply(a, self._cache[1])

    @torch.no_grad()
    def diagnostics(self):
        # Q-I is already available. Measure the mathematical rotation, before
        # the correction matrix is rounded for the tensor-core product.
        d = self.deltas().double()
        eye = torch.eye(d.size(-1), device=d.device, dtype=d.dtype)
        q = eye + d
        deviation = d.norm(dim=(-2, -1))
        error = (q.transpose(-1, -2) @ q - eye).abs().amax(dim=(-2, -1))
        rows = torch.stack((deviation, deviation / math.sqrt(d.size(-1)), error), dim=1).tolist()
        return {f"{'attn' if i % 2 == 0 else 'ffn'}_{i // 2 + 1:02d}":
                dict(frobenius=f, relative_frobenius=r, max_orthogonality_error=e)
                for i, (f, r, e) in enumerate(rows)}


class Orthogonal(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _shell_initializes_embeddings
        self.residual_maps = ResidualMaps(config.width, config.option("groups"), 2 * config.n_layer)

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        cos_sin = self.cos[:, :idx.size(1)], self.sin[:, :idx.size(1)]
        deltas = self.residual_maps.deltas().unbind(0)
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            a, f = self.residual_maps[2*i], self.residual_maps[2*i+1]
            h = a.apply_branch(h, deltas[2*i], layer.attn, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=idx.size(1), ve=ve is not None, mixer="softmax", residual=self.config.method)
            h = f.apply_branch(h, deltas[2*i+1], layer.mlp)
        return h, None


model = Orthogonal
