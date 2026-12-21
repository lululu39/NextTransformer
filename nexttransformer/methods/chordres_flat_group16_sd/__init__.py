"""Condition Group16 retention on incoming memory and observed displacement."""
import torch
from torch import nn

from nexttransformer.methods.chordres_flat_delta_group16 import GroupSite
from nexttransformer.methods.chordres_flat_group16_add import Group16Add, frozen as frozen


class StateGateSite(GroupSite):
    def __init__(self, width, terminal):
        super().__init__(width, terminal)
        if not terminal:
            self.state_weight = nn.Parameter(torch.zeros(32, width))

    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        if hasattr(self, "state_weight"):
            self.state_weight.zero_()


class Group16StateDependent(Group16Add):
    site_class = StateGateSite

    @staticmethod
    def gate_weight(site):
        # The original h terms and both new projections share the memory scale.
        return site.state_weight * site.mix_scales[2]


model = Group16StateDependent
