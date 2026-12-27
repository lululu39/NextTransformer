"""Signed VelRes with one token-dependent step and four-band G16 retention."""
from nexttransformer.methods.velres_signed import SignedVelRes, frozen as frozen


class UnsplitVelRes(SignedVelRes):
    unsplit = True
    fixed_beta = None


model = UnsplitVelRes
