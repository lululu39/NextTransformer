"""Two streams with grouped signed reads and an optional scalar step."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.methods.memres_g16_momentum import (
    GATE_EPS, MomentumSite, _embedding_reset_by_shell, frozen as frozen,
)
from nexttransformer.methods.velres import VelRes
from nexttransformer.models.lm import ReferenceLM

GROUPS = 16
TAU = .05


def unit(x):
    return x * x.square().mean(-1, keepdim=True).clamp_min(1.e-12).rsqrt()


def grouped_product(gate, x):
    return (gate[..., None] * x.unflatten(-1, (GROUPS, -1))).flatten(-2)


def reference_read(h, v, weight, bias, scales, velocity_weight=None, *, summed=False, gate_lambda=None):
    x, m = h.to(weight.dtype), v.to(weight.dtype)
    h2 = x.square().mean(-1, keepdim=True)
    inv = (h2 + GATE_EPS).rsqrt()
    soft = m * (m.square().mean(-1, keepdim=True) + TAU**2).rsqrt()
    # [mu:16, beta:16, eta:1, alpha:1] for a global Delta write.
    families = weight.size(0) // GROUPS
    scale = scales[:families].repeat_interleave(GROUPS)
    if weight.size(0) % GROUPS:
        scale = torch.cat((scale, scales[families:]))
    if summed:
        gate_v = soft if gate_lambda is None else gate_lambda * soft
        z = F.linear(x * inv + gate_v, weight)
    else:
        z = F.linear(x, weight) * inv
        if velocity_weight is not None:
            z = z + F.linear(soft, velocity_weight)
    z = z * scale + bias
    mu = 2 * torch.tanh(.5 * z[..., :GROUPS])
    gates = mu
    if weight.size(0) > GROUPS:
        has_step = weight.size(0) in (34, 49)
        controls = z[..., 16:-1] if has_step else z[..., 16:]
        gates = torch.cat((mu, controls.sigmoid()), -1)
        if has_step:
            gates = torch.cat((gates, 2 * z[..., -1:].sigmoid()), -1)
    position = unit(x) if velocity_weight is None and not summed else x * h2.clamp_min(1.e-12).rsqrt()
    return unit(position + grouped_product(mu, soft)).to(h.dtype), gates


def reference_write(h, v, u, gates, delta=None, *, group_delta=False):
    if gates.size(-1) == 34:
        # The prediction and its residual are scalar across the full width.
        prior = grouped_product(gates[..., 16:32], v)
        step = gates[..., 33:34] * u
        alignment = (prior * step).sum(-1, keepdim=True)
        ratio = alignment / (step.square().sum(-1, keepdim=True) + GATE_EPS)
        velocity = prior + gates[..., 32:33] * (1 - ratio) * step
        return (h + step).to(h.dtype), velocity.to(v.dtype)
    beta, eta = gates[..., 16:48].chunk(2, -1)
    if gates.size(-1) == 49:
        u = u * gates[..., 48:]
    kept = grouped_product(beta, v)
    if group_delta:
        # Only the write direction is local. All gates still see the full width.
        prior = kept.unflatten(-1, (GROUPS, -1))
        step = u.unflatten(-1, (GROUPS, -1))
        ratio = (prior * step).sum(-1) / (step.square().sum(-1) + GATE_EPS)
        eta = eta * (1 - ratio)
    if delta is not None:
        kept = kept + (delta @ kept.unflatten(-1, (GROUPS, -1))).flatten(-2)
    velocity = kept + grouped_product(eta, u)
    return (h + u).to(h.dtype), velocity.to(v.dtype)


class Prepared(NamedTuple):
    velocity: torch.Tensor
    query: torch.Tensor
    gates: torch.Tensor


class GroupedSite(nn.Module):
    """The head reads the same two updated states, with just the 16 signed gates."""
    step = MomentumSite.step
    summed = False
    channel_mix = False
    global_delta = False
    group_delta = False
    alpha_init = .05

    def __init__(self, width, *, readout=False, scalar_step=False, velocity_gates=False):
        super().__init__()
        families = 1 if readout else 3
        self.scalar_step = scalar_step and not readout
        if self.global_delta and not readout:
            assert self.summed and self.scalar_step
            rows = 2 * GROUPS + 2
        else:
            rows = families * GROUPS + int(self.scalar_step)
        self.token_weight = nn.Parameter(torch.empty(rows, width))
        self.velocity_weight = nn.Parameter(torch.empty_like(self.token_weight)) if velocity_gates else None
        self.gate_lambda = nn.Parameter(torch.empty(width)) if self.channel_mix else None
        self.bias = nn.Parameter(torch.empty(rows))
        self.mix_scales = nn.Parameter(torch.empty(families + int(self.scalar_step)))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.token_weight.zero_()
        if self.velocity_weight is not None:
            self.velocity_weight.zero_()
        if self.gate_lambda is not None:
            self.gate_lambda.fill_(1.)
        self.bias.zero_()
        self.mix_scales.fill_(.01)
        if self.scalar_step:
            self.bias[-1] = math.log(self.alpha_init / (2. - self.alpha_init))

    def boundary(self, h, v, u=None, gates=None, delta=None):
        from .kernels import Boundary
        return Boundary.apply(h, v, u, gates, self.token_weight, self.bias, self.mix_scales,
                              delta, self.velocity_weight)

    def forward(self, h, memory, *, for_write=False):
        if isinstance(memory, Prepared):
            v, q, gates = memory
        elif h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            h, v, q, gates = self.boundary(h, memory)
        else:
            v = h.new_zeros((1, 1, h.size(-1))) if memory is None else memory
            q, gates = reference_read(h, v, self.token_weight, self.bias, self.mix_scales,
                                      self.velocity_weight, summed=self.summed,
                                      gate_lambda=self.gate_lambda)
        return (q, gates, h, v) if for_write else (q, gates)

    def write(self, h, v, u, gates, next_site=None):
        delta = None
        if isinstance(next_site, tuple):
            next_site, delta = next_site
        if next_site is not None and h.is_cuda and h.dtype == torch.bfloat16 and h.size(-1) == 1536:
            y, m, q, c = next_site.boundary(h, v, u, gates, delta)
            return y, Prepared(m, q, c)
        return reference_write(h, v, u, gates, delta, group_delta=self.group_delta)


class SimpleVelRes(ReferenceLM):
    site_type = GroupedSite
    scalar_step = False
    velocity_gates = False

    # The independent final signed read already normalizes the mixture.
    _readout = VelRes._readout

    def __init__(self, config):
        super().__init__(config)
        if config.width % GROUPS:
            raise ValueError("G16 requires 16 equal channel groups")
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _embedding_reset_by_shell
        self.residual_maps = nn.ModuleList(
            self.site_type(config.width, scalar_step=self.scalar_step, velocity_gates=self.velocity_gates)
            for _ in range(2 * config.n_layer)
        )
        self.residual_maps.append(self.site_type(config.width, readout=True, velocity_gates=self.velocity_gates))

    def _write_targets(self):
        return iter(list(self.residual_maps)[1:])

    def _ordinary_hidden(self, idx):
        targets = self._write_targets()
        h = self._embed_reference(idx)
        # All tokens have the same fixed initial velocity. The joint gate
        # projects this one row before broadcasting, then writes a full state.
        v = None if self.velocity_gates else torch.zeros_like(h)
        length = idx.size(1)
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, self.config.n_layer)
            attn, mlp = self.residual_maps[2 * i], self.residual_maps[2 * i + 1]
            h, v = attn.step(h, v, layer.attn, ve, cos_sin, window, None, next_site=next(targets))
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, v = mlp.step(h, v, layer.mlp, next_site=next(targets))
        return self.residual_maps[-1](h, v)[0], None


model = SimpleVelRes
