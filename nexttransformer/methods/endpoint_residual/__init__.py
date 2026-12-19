"""One prediction of the final hidden state per complete Transformer block."""
import torch
from torch import nn

from nexttransformer.methods.chordres_update_soft_force import _embedding_reset_by_shell, frozen as frozen
from nexttransformer.models.backbone import norm
from nexttransformer.models.lm import ReferenceLM


def transition(h, y, f, feedback, remaining):
    """Move toward p, then use p to condition only the next attention read."""
    p = y + f
    dtype = torch.promote_types(h.dtype, torch.float32)
    x, target = h.to(dtype), p.to(dtype)
    h = (x + (target - x) / remaining).to(h.dtype)
    q = h.to(dtype) + feedback * (target - h.to(dtype))
    return h, norm(q.to(h.dtype))


class EndpointResidual(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _embedding_reset_by_shell
        self.feedback = nn.Parameter(torch.zeros(config.n_layer - 1))

    @torch.no_grad()
    def init_weights(self):
        super().init_weights()
        self.feedback.zero_()

    def _ordinary_hidden(self, idx):
        h = self._embed_reference(idx)
        read = norm(h)
        step = transition
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import Step
            step = Step.apply

        length = idx.size(1)
        cos_sin = self.cos[:, :length], self.sin[:, :length]
        feedback = (self.feedback if torch.is_grad_enabled() else self.feedback.detach()).unbind()
        depth = self.config.n_layer
        for i, layer in enumerate(self.transformer.h):
            ve = self.value_embeds[str(i)](idx).to(h.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, depth)
            y = h + layer.attn(read, ve, cos_sin, window, None)
            self._record("block", physical=i, virtual=i, window=window[0], tokens=idx.numel(),
                         sequence_len=length, ve=ve is not None, mixer="softmax", residual=self.config.method)
            f = layer.mlp(norm(y))
            if i == depth - 1:
                return y + f, None
            h, read = step(h, y, f, feedback[i], depth - i)


model = EndpointResidual
