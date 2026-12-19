"""Decouple the target angle and the directional preference in single-head Arc."""
import torch

from nexttransformer.methods.chordres_arc import ArcChord, frozen as frozen
from nexttransformer.methods.chordres_update_soft_force import ChordSite


class AngleSite(ChordSite):
    @torch.no_grad()
    def reset_parameters(self):
        super().reset_parameters()
        # The common read packs [softplus(raw angle), softplus(kappa)].
        # Bias kappa to zero for equal treatment of all directions at init.
        self.steps[1].zero_()


class AngleArc(ArcChord):
    site_class = AngleSite
    explicit_angle = True


model = AngleArc
