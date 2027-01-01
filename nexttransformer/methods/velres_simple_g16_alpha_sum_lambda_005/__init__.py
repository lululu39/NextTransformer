"""Keep the original 0.05 VelRes-Sum step and learn channel-wise gate input mixing."""
from nexttransformer.methods.velres_simple_g16_alpha_sum_lambda import (
    LambdaSite, LambdaVelRes, ffn as ffn, frozen as frozen,
)


class SmallStepSite(LambdaSite):
    alpha_init = .05


class SmallStepVelRes(LambdaVelRes):
    site_type = SmallStepSite


model = SmallStepVelRes
