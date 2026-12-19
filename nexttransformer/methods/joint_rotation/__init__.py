"""Correct the velocity with one branch, then jointly rotate position and velocity."""
import torch
from torch import nn

from nexttransformer.methods.chordres_update_soft_force import _embedding_reset_by_shell, frozen as frozen
from nexttransformer.models.backbone import norm
from nexttransformer.models.lm import ReferenceLM


def transition(h, v, update, weight, bias, terminal=False):
    """Torch reference. The angle uses the incoming h and a pre-scaled projection."""
    dtype = h.dtype
    x = h.to(weight.dtype)
    corrected = v.to(weight.dtype) + update.to(weight.dtype)
    inv = (x.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps).rsqrt()
    theta = bias + (x * weight).sum(-1, keepdim=True) * inv
    c, s = theta.cos(), theta.sin()
    hn = (c * x + s * corrected).to(dtype)
    if terminal:
        return hn, None, None
    vn = (c * corrected - s * x).to(dtype)
    return hn, vn, norm(hn)


class Angle(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, width))
        self.scale = nn.Parameter(torch.empty(1))
        self.bias = nn.Parameter(torch.empty(1))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.weight.zero_()
        self.scale.fill_(.01)
        self.bias.fill_(.01)  # An all-zero schedule would block every branch at init.

    def forward(self, h, v, update, terminal=False):
        step = transition
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Step
            step = Step.apply
        return step(h, v, update, self.weight * self.scale, self.bias, terminal)


class JointRotation(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _embedding_reset_by_shell
        self.residual_maps = nn.ModuleList(Angle(config.width) for _ in range(2 * config.n_layer))

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        v, read = torch.zeros_like(h), norm(h)
        length, depth = idx.size(1), self.config.n_layer
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            u = layer.attn(read, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            h, v, read = self.residual_maps[2 * i](h, v, u)
            h, v, read = self.residual_maps[2 * i + 1](h, v, layer.mlp(read), terminal=i == depth - 1)
        return h, None


model = JointRotation
