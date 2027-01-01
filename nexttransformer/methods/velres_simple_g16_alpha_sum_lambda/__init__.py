"""Per-channel velocity scaling only in the shared gate input, with unit initial steps."""
from nexttransformer.methods.single_stream_g16_dual_step_read import ffn as ffn
from nexttransformer.methods.velres_simple_g16_alpha_sum import SumSite, SumVelRes, frozen as frozen


class LambdaSite(SumSite):
    channel_mix = True
    alpha_init = 1.


class LambdaVelRes(SumVelRes):
    site_type = LambdaSite


model = LambdaVelRes
