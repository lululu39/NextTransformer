"""Use an independent velocity projection only for the final signed read."""
from nexttransformer.methods.velres_simple_g16 import GroupedSite
from nexttransformer.methods.velres_simple_g16_alpha_sum import (
    SumSite, SumVelRes, ffn as ffn, frozen as frozen,
)


class SplitReadoutVelRes(SumVelRes):
    @staticmethod
    def site_type(width, *, readout=False, scalar_step=False, velocity_gates=False):
        if readout:
            return GroupedSite(width, readout=True, velocity_gates=True)
        return SumSite(width, scalar_step=scalar_step, velocity_gates=velocity_gates)


model = SplitReadoutVelRes
