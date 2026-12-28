"""Single-stream FoldRes on the full-attention Dense shell."""
import torch
from torch import nn

from nexttransformer.models.backbone import norm
from nexttransformer.models.lm import ReferenceLM


class Fold(nn.Module):
    counts = None
    elements = 0

    def forward(self, h, u):
        grad = torch.is_grad_enabled()
        # Exclude rank zero's extra no-grad training audit from the observed batch.
        counts = self.counts if grad or not self.training else None
        if counts is not None:
            self.elements += h.numel()
        if (h.is_cuda and h.dtype == u.dtype == torch.bfloat16 and h.shape == u.shape
                and h.is_contiguous() and u.is_contiguous() and h.numel()):
            from .kernels import FusedFold
            return FusedFold.apply(h, u, counts, grad and (h.requires_grad or u.requires_grad))
        if counts is not None:
            with torch.no_grad():
                counts[0].add_((2 * h.abs() < 0.5 * u.abs()).sum())
        # Real abs with the same zero subgradient, using ops in the FLOP ledger.
        b = 0.5 * (u * u.sign())
        return h + u - torch.clamp(2 * h, min=-b, max=b)


class FoldBlock(nn.Module):
    def __init__(self, original, config, index):
        super().__init__()
        self.attn = original.attn
        self.mlp = original.mlp
        self.attn_add = Fold()
        self.ffn_add = Fold()

    def forward(self, h, ve, cos_sin, window_size, kv_cache):
        u = self.attn(norm(h), ve, cos_sin, window_size, kv_cache)
        h = self.attn_add(h, u)
        return self.ffn_add(h, self.mlp(norm(h)))


def _shell_initializes_embeddings():
    """Leave the RNG at the point where Dense starts its native embedding initialization."""


class FoldRes(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        # The plugin reset pass would otherwise initialize every embedding twice.
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                module.reset_parameters = _shell_initializes_embeddings


block = FoldBlock
model = FoldRes
