"""Spherical Chord with six position-conditioned controls and zero initial velocity."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.models.backbone import norm
from nexttransformer.models.lm import ReferenceLM

FORCE_TAU = 0.05
GATE_EPS = 1e-6
frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def unit_rms(x):
    x = x.to(torch.promote_types(x.dtype, torch.float32))
    return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()


def _embedding_reset_by_shell():
    """The shell initializes embeddings once with the same RNG stream as residual_standard."""


def token_reference_read(h, v, weight, mu, steps, beta, gains, scales):
    dtype = weight.dtype
    position = h.to(dtype)
    inverse_rms = (position.square().mean(-1, keepdim=True) + GATE_EPS).rsqrt()
    z = F.linear(position, weight) * inverse_rms
    m = z[..., :1] * scales[0] + mu
    raw_steps = z[..., 1:3] * scales[1] + steps
    pivot = raw_steps.detach().clamp_min(0)
    alpha = pivot + ((-pivot).exp() + (raw_steps - pivot).exp()).log()
    if beta is None:
        retention = torch.full_like(m, 0.5)
        gamma = torch.full_like(alpha, 0.5)
    else:
        retention = (z[..., 3:4] * scales[2] + beta).sigmoid()
        gamma = z[..., 4:6] * scales[2] + gains
    controls = torch.cat((m, alpha, retention, gamma), -1)
    offset = m * v.to(dtype)
    read = (h.to(dtype) + offset) * (1 + offset.square().mean(-1, keepdim=True)).rsqrt()
    return norm(read.to(h.dtype)), controls


def token_reference_write(h, v, force, controls):
    state_dtype = h.dtype
    h, v = h.to(controls.dtype), v.to(controls.dtype)
    _, alpha_perp, alpha_par, beta, gamma_par, gamma_perp = controls.unsqueeze(
        -1
    ).unbind(-2)
    force = force.to(controls.dtype)
    delta = force * (force.square().mean(-1, keepdim=True) + FORCE_TAU**2).rsqrt()
    along = (delta * v).mean(-1, keepdim=True) / v.square().mean(
        -1, keepdim=True
    ).clamp_min(1e-12)
    nxt = unit_rms(h + alpha_perp * delta + ((alpha_par - alpha_perp) * along) * v)
    chord = nxt - h

    def project(x):
        return x - (x * nxt).mean(-1, keepdim=True) * nxt

    u, d = project(v), project(chord)
    parallel = (u * d).mean(-1, keepdim=True) / u.square().mean(
        -1, keepdim=True
    ).clamp_min(1e-12)
    # This arrangement recovers the original write at gamma_par = gamma_perp = 1-beta.
    velocity = (
        project(beta * v + gamma_perp * chord)
        + ((gamma_par - gamma_perp) * parallel) * u
    )
    return nxt.to(state_dtype), velocity.to(state_dtype)


class ChordSite(nn.Module):
    def __init__(self, width, terminal):
        super().__init__()
        self.mu = nn.Parameter(torch.empty(1))
        self.steps = nn.Parameter(torch.empty(2))
        self.beta = None if terminal else nn.Parameter(torch.empty(1))
        self.velocity_gains = None if terminal else nn.Parameter(torch.empty(2))
        self.token_weight = nn.Parameter(torch.empty(3 if terminal else 6, width))
        self.mix_scales = nn.Parameter(torch.empty(2 if terminal else 3))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.mu.zero_()
        self.steps.fill_(math.log(math.expm1(0.05)))
        if self.beta is not None:
            self.beta.zero_()
            self.velocity_gains.fill_(0.5)
        self.token_weight.zero_()
        self.mix_scales.fill_(0.01)

    def forward(self, h, v):
        args = (h, v, self.token_weight, self.mu, self.steps, self.beta,
                self.velocity_gains, self.mix_scales)
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .read_kernels import TokenRead
            return TokenRead.apply(*args)
        return token_reference_read(*args)


def initial_state(x, groups):
    if groups != 1:
        x = x.unflatten(-1, (groups, x.size(-1) // groups))
    h = unit_rms(x).to(x.dtype)
    return h, torch.zeros_like(h)


def write(h, v, force, controls):
    force = force.reshape_as(h)
    if h.is_cuda and h.dtype == torch.bfloat16:
        from .kernels import SoftUpdateWrite
        return SoftUpdateWrite.apply(h, v, force, controls)
    return token_reference_write(h, v, force, controls)


class SoftUpdateChord(ReferenceLM):
    groups = 1
    site_class = ChordSite
    recursive = False

    def __init__(self, config):
        super().__init__(config)
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _embedding_reset_by_shell
        blocks = len(self.transformer.h)
        self.residual_maps = nn.ModuleList(
            self.site_class(config.width, i == 2 * blocks - 1) for i in range(2 * blocks)
        )
        if self.recursive:
            core = list(range(config.pre_layers, config.pre_layers + config.core_layers))
            if config.post_layers < 1 or blocks != config.pre_layers + config.core_layers + config.post_layers:
                raise ValueError("recursive Chord requires pre + core + post physical layers and a coda")
            self.block_order = (*range(config.pre_layers), *core * config.loops, *range(core[-1] + 1, blocks))
        else:
            self.block_order = tuple(range(blocks))

    def _ordinary_hidden(self, idx):
        x = self._embed_reference(idx)
        h, v = initial_state(x, self.groups)
        cos_sin = self.cos[:, :idx.size(1)], self.sin[:, :idx.size(1)]
        for virtual, i in enumerate(self.block_order):
            layer = self.transformer.h[i]
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            window = self._window(virtual, len(self.block_order))
            q, controls = self.residual_maps[2 * i](h, v)
            force = layer.attn(q.reshape_as(x), ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=virtual, window=window[0], tokens=idx.numel(),
                         sequence_len=idx.size(1), ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, v = write(h, v, force, controls)
            q, controls = self.residual_maps[2 * i + 1](h, v)
            h, v = write(h, v, layer.mlp(q.reshape_as(x)), controls)
        return h.reshape_as(x), None


model = SoftUpdateChord
