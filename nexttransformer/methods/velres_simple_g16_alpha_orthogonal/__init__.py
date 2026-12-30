"""Simple VelRes + alpha, rotating only the retained velocity."""
import torch
from torch import nn

from nexttransformer.methods.single_stream_g16_dual_step_read import ffn as ffn
from nexttransformer.methods.single_stream_g16_orthogonal import ResidualMaps
from nexttransformer.methods.velres_simple_g16 import GROUPS
from nexttransformer.methods.velres_simple_g16_alpha import ScaledSimpleVelRes, frozen as frozen


class VelocityMaps(ResidualMaps):
    """Reuse the Cayley solve, cache and diagnostics. The readout has no rotation."""

    def __init__(self, sites):
        nn.ModuleList.__init__(self, sites)
        self.A = nn.Parameter(torch.zeros(len(sites) - 1, GROUPS, GROUPS, dtype=torch.float32))
        self._cache = None


class OrthogonalVelocity(ScaledSimpleVelRes):
    def __init__(self, config):
        super().__init__(config)
        self.residual_maps = VelocityMaps(self.residual_maps)

    def _write_targets(self):
        # Each fused boundary writes site i, then reads site i+1.
        return zip(super()._write_targets(), self.residual_maps.deltas().unbind(0), strict=True)


model = OrthogonalVelocity
