"""Four local Chord heads with independently initialized velocity retention."""
import math

import torch
from torch import nn

from nexttransformer.methods.chordres_update_soft_force import SoftUpdateChord, frozen as frozen, token_reference_read

GROUPS = 4
INITIAL_RETENTIONS = (0.2, 0.4, 0.6, 0.8)


class GroupedSite(nn.Module):
    def __init__(self, width, terminal):
        super().__init__()
        if width % GROUPS:
            raise ValueError(
                "Four-channel-group Chord requires width divisible by four"
            )
        count = 3 if terminal else 6
        self.token_weight = nn.Parameter(torch.empty(GROUPS, count, width // GROUPS))
        self.bias = nn.Parameter(torch.empty(GROUPS, count))
        self.mix_scales = nn.Parameter(torch.empty(GROUPS, 2 if terminal else 3))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        self.token_weight.zero_()
        self.bias.zero_()
        self.bias[:, 1:3].fill_(math.log(math.expm1(0.05)))
        if self.bias.shape[1] == 6:
            self.bias[:, 3].copy_(self.bias.new_tensor([math.log(b / (1 - b)) for b in INITIAL_RETENTIONS]))
            self.bias[:, 4:].fill_(0.5)
        self.mix_scales.fill_(0.01)

    def forward(self, h, v):
        if h.is_cuda and h.dtype == torch.bfloat16:
            from .kernels import GroupedRead

            return GroupedRead.apply(
                h, v, self.token_weight, self.bias, self.mix_scales
            )
        reads, controls = [], []
        for i, (position, velocity) in enumerate(zip(h.unbind(-2), v.unbind(-2))):
            b = self.bias[i]
            terminal = b.numel() == 3
            q, c = token_reference_read(
                position,
                velocity,
                self.token_weight[i],
                b[:1],
                b[1:3],
                None if terminal else b[3:4],
                None if terminal else b[4:6],
                self.mix_scales[i],
            )
            reads.append(q)
            controls.append(c)
        return torch.stack(reads, -2), torch.stack(controls, -2)


class FourGroupChord(SoftUpdateChord):
    groups = GROUPS
    site_class = GroupedSite


model = FourGroupChord
