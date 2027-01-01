"""G16 retention and 16 group-local Delta corrections per token and sublayer."""
from nexttransformer.methods.velres_simple_g16_alpha_sum import (
    SumSite, SumVelRes, ffn as ffn, frozen as frozen,
)


class GroupDeltaSite(SumSite):
    group_delta = True


class GroupDeltaVelRes(SumVelRes):
    site_type = GroupDeltaSite


model = GroupDeltaVelRes
