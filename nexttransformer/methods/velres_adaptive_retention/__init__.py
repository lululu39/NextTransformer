"""Signed VelRes with 16 independent retentions initialized to identity."""
from nexttransformer.methods.velres_signed import SignedVelRes, frozen as frozen


class AdaptiveRetention(SignedVelRes):
    beta_scale = 2.
    rates = (1.,) * 16


model = AdaptiveRetention
