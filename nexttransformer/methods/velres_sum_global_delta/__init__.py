"""G16 retention and one full-width Delta correction per token and sublayer."""
from nexttransformer.methods.velres_simple_g16_alpha_sum import (
    SumSite, SumVelRes, ffn as ffn, frozen as frozen,
)


class GlobalDeltaSite(SumSite):
    global_delta = True


class GlobalDeltaVelRes(SumVelRes):
    site_type = GlobalDeltaSite


model = GlobalDeltaVelRes
