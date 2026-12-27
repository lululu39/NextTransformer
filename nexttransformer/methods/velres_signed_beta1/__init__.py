"""Signed VelRes with fixed retention beta = 1."""
from nexttransformer.methods.velres_signed import SignedVelRes, frozen as frozen


class FixedRetention(SignedVelRes):
    fixed_beta = 1


model = FixedRetention
