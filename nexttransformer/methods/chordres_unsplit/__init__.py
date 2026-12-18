"""Ablation B: a single step size and a single displacement gain per token."""
import torch
from torch import nn

from nexttransformer.methods.chordres_update_soft_force import (
    ChordSite, SoftUpdateChord, frozen as frozen, token_reference_read,
)


class UnsplitSite(ChordSite):
    def __init__(self, width, terminal):
        super().__init__(width, terminal)
        self.steps = nn.Parameter(torch.empty(1))
        if not terminal:
            self.velocity_gains = nn.Parameter(torch.empty(1))
        self.token_weight = nn.Parameter(torch.empty(2 if terminal else 4, width))
        self.reset_parameters()

    def forward(self, h, v):
        # Tie the two directions before the original fused read. Autograd sums
        # both gradient contributions into the same parameter and Adam moment.
        mu, step, *velocity = self.token_weight.unbind()
        rows = [mu, step, step]
        gains = None
        if self.beta is not None:
            beta, gain = velocity
            rows.extend((beta, gain, gain))
            gains = self.velocity_gains.expand(2).contiguous()
        args = (h, v, torch.stack(rows), self.mu, self.steps.expand(2).contiguous(),
                self.beta, gains, self.mix_scales)
        if h.is_cuda and h.dtype == torch.bfloat16:
            from nexttransformer.methods.chordres_update_soft_force.read_kernels import TokenRead
            return TokenRead.apply(*args)
        return token_reference_read(*args)


class UnsplitChord(SoftUpdateChord):
    site_class = UnsplitSite


model = UnsplitChord
