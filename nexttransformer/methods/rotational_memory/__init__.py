"""Additive Dense residuals with a separate memory rotated by each residual update."""
import torch
from torch import nn

from nexttransformer.methods.chordres_arc import rotation_coefficients
from nexttransformer.methods.chordres_update_soft_force import _embedding_reset_by_shell, frozen as frozen
from nexttransformer.models.backbone import norm
from nexttransformer.models.lm import ReferenceLM


def read_memory(h, m, gain):
    dtype = torch.promote_types(h.dtype, torch.float32)
    return norm((h.to(dtype) + gain * m.to(dtype)).to(h.dtype))


def rotate(h, m, u, eta):
    """Apply exp(eta * (u h^T - h u^T) / D) to m without forming the matrix."""
    def dot(x, y):
        return (x * y).mean(-1, keepdim=True)

    dtype = torch.promote_types(h.dtype, torch.float32)
    h, m, u = h.to(dtype), m.to(dtype), u.to(dtype)
    # Removing the parallel component preserves the generator. The squared
    # angle then needs no subtraction of nearly equal squared dot products.
    a = dot(h, h)
    t = u - (dot(h, u) / a.clamp_min(1e-20)) * h
    b = dot(t, t)
    p, q = dot(h, m), dot(t, m)
    _, sinc, cosc = rotation_coefficients(eta.square() * a * b)
    s, z = eta * sinc, eta.square() * cosc
    return m + (s * p + z * a * q) * t + (z * b * p - s * q) * h


def transition(h, m, u, eta, gain):
    h_next = h + u
    m_next = rotate(h, m, u, eta).to(m.dtype)
    return h_next, m_next, read_memory(h_next, m_next, gain)


class RotationalMemory(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _embedding_reset_by_shell
        self.initial_memory = nn.Parameter(torch.empty(config.width))
        self.read_gain = nn.Parameter(torch.empty(2 * config.n_layer))
        self.turn = nn.Parameter(torch.empty(2 * config.n_layer - 1))

    @torch.no_grad()
    def init_weights(self):
        super().init_weights()
        self.initial_memory.normal_()
        self.initial_memory.div_(self.initial_memory.square().mean().sqrt())
        self.read_gain.zero_()
        self.turn.fill_(1.)

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        m = self.initial_memory.to(h.dtype).expand_as(h)
        gains, turns = self.read_gain.unbind(), self.turn.unbind()
        read = read_memory(h, m, gains[0])
        step = transition
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Step
            step = Step.apply

        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            u = layer.attn(read, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, m, read = step(h, m, u, turns[2*i], gains[2*i+1])
            u = layer.mlp(read)
            if i == depth - 1:
                return h + u, None
            h, m, read = step(h, m, u, turns[2*i+1], gains[2*i+2])


model = RotationalMemory
