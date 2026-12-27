"""Signed VelRes with one token-dependent step and fixed beta = 1 retention."""
from nexttransformer.methods.velres_signed import SignedVelRes, frozen as frozen


class UnsplitVelRes(SignedVelRes):
    unsplit = True
    fixed_beta = 1


model = UnsplitVelRes
