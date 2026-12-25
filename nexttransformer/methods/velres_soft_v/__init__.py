"""Use Chord's soft RMS denominator only on the velocity input to each VelRes read."""
from nexttransformer.methods.velres import VelRes, frozen as frozen


class SoftVelocityVelRes(VelRes):
    velocity_tau = 0.05


model = SoftVelocityVelRes
