"""The static six-control Chord from rest with only attention VE removed."""
from torch import nn

from nexttransformer.methods.chordres_soft_force_static_zero import StaticSixZeroChord, frozen as frozen


class StaticSixZeroWithoutVE(StaticSixZeroChord):
    def __init__(self, config):
        super().__init__(config)
        self.value_embeds = nn.ModuleDict()
        for layer in self.transformer.h:
            layer.attn.ve_gate = None


model = StaticSixZeroWithoutVE
