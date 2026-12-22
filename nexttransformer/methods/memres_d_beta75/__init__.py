"""MemRes-D with one full-width memory, 16 retention gates and a global Delta write."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.models.lm import ReferenceLM

GROUPS = 16
GATE_EPS = 1e-6
KEY_REL_TOL_SQ = 1e-12
frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def reference_read(h, memory, weight, bias):
    """Normalize the gate input and the lookahead separately, once each."""
    x = h.to(weight.dtype)
    if weight.size(0) == 3:
        inv = (x.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt()
        z = F.linear(x, weight) * inv + bias
        mu = z[..., :1]
        controls = torch.cat((mu, F.softplus(z[..., 1:3])), -1)
    else:
        # Preserve the checkpoint layout and the order of FP gradient accumulation.
        # The read activates beta[0]. The write activates eta and beta[1:16].
        z = F.linear(x, weight) * (x.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt() + bias
        controls = torch.cat((z[..., :1], F.softplus(z[..., 1:3]), z[..., 3:4].sigmoid(), z[..., 4:]), -1)
        mu = z[..., :1]
    raw = x + mu * memory.to(x.dtype)
    q = raw * raw.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()
    return q.to(h.dtype), controls


def reference_write(h, memory, force, controls):
    """Take the position step, then correct retained memory along its complementary displacement."""
    f, m = force.to(controls.dtype), memory.to(controls.dtype)
    if controls.size(-1) == 3:
        _, perp, par = controls.split(1, dim=-1)
    else:
        _, perp, par, beta0, eta_logit = controls[..., :5].split(1, dim=-1)
        beta = torch.cat((beta0, controls[..., 5:].sigmoid()), -1)
        beta = beta.unsqueeze(-1).expand(*beta.shape, h.size(-1) // GROUPS).reshape_as(h)
    along = (f * m).mean(-1, keepdim=True) / m.square().mean(-1, keepdim=True).clamp_min(1e-12)
    step = perp * f + ((par - perp) * along) * m
    x = h.to(step.dtype) + step
    if controls.size(-1) == 3:
        return x.to(h.dtype), None

    xx = x.square().sum(-1, keepdim=True)
    u = step - ((step * x).sum(-1, keepdim=True) / torch.where(xx > 0, xx, 1.)) * x
    prior = beta * m
    uu = u.square().sum(-1, keepdim=True)
    # Skip a vanishing or collinear key. Retention still applies.
    valid = uu > KEY_REL_TOL_SQ * step.square().sum(-1, keepdim=True)
    prediction = (u * prior).sum(-1, keepdim=True) / torch.where(valid, uu, 1.)
    gain = torch.where(valid, eta_logit.sigmoid() * (1. - prediction), 0.)
    return x.to(h.dtype), (prior + gain * u).to(memory.dtype)


class MemResSite(nn.Module):
    """One control projection per sublayer, with a read-only terminal FFN."""

    def __init__(self, width, terminal=False):
        super().__init__()
        if width % GROUPS:
            raise ValueError("MemRes-D requires 16 equal channel groups")
        # Preserve parameter order for sharded optimizer checkpoints.
        self.mu = nn.Parameter(torch.empty(1))
        self.steps = nn.Parameter(torch.empty(2))
        self.token_weight = nn.Parameter(torch.empty(3 if terminal else 4 + GROUPS, width))
        self.mix_scales = nn.Parameter(torch.empty(2 if terminal else 3))
        if not terminal:
            self.write_bias = nn.Parameter(torch.empty(1 + GROUPS))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.mu.zero_()
        self.steps.fill_(math.log(math.expm1(.05)))
        self.token_weight.zero_()
        self.mix_scales.fill_(.01)
        if hasattr(self, "write_bias"):
            self.write_bias.fill_(math.log(3.))  # beta = 0.75
            self.write_bias[1].zero_()  # eta = 0.5

    def forward(self, h, memory):
        scales = [self.mix_scales[:1], self.mix_scales[1:2].expand(2)]
        bias = [self.mu, self.steps]
        if hasattr(self, "write_bias"):
            scales.append(self.mix_scales[2:].expand(1 + GROUPS))
            bias.append(self.write_bias)
        weight = self.token_weight * torch.cat(scales)[:, None]
        bias = torch.cat(bias)
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Read
            return Read.apply(h, memory, weight, bias)
        return reference_read(h, memory, weight, bias)


def _embedding_reset_by_shell():
    """The native shell seeds embeddings. Skip the plugin pass's extra random draw."""


class MemResD(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _embedding_reset_by_shell
        count = 2 * len(self.transformer.h)
        self.residual_maps = nn.ModuleList(
            MemResSite(config.width, terminal=i == count - 1) for i in range(count)
        )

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


model = MemResD
