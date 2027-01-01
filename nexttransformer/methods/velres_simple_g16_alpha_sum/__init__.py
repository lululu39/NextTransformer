"""Predict the controls from one projection of normalized h plus soft-normalized v."""
from nexttransformer.methods.single_stream_g16_dual_step_read import ffn as ffn
from nexttransformer.methods.velres_simple_g16 import GroupedSite
from nexttransformer.methods.velres_simple_g16_alpha import ScaledSimpleVelRes, frozen as frozen


class SumSite(GroupedSite):
    summed = True

    def boundary(self, h, v, u=None, gates=None, delta=None):
        from .kernels import SumBoundary

        return SumBoundary.apply(h, v, u, gates, self.token_weight, self.bias, self.mix_scales,
                                 self.gate_lambda, self.group_delta)


class SumVelRes(ScaledSimpleVelRes):
    site_type = SumSite


model = SumVelRes
