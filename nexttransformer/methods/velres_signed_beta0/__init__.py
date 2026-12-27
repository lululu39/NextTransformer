"""Signed VelRes with fixed retention beta = 0."""
from nexttransformer.methods.velres_signed import SignedVelRes, frozen as frozen


class FixedRetention(SignedVelRes):
    fixed_beta = 0


model = FixedRetention
