"""VelRes with both directional displacement gains bounded by two."""
from nexttransformer.methods.velres_soft_v import SoftVelocityVelRes, frozen as frozen


class BoundedVelRes(SoftVelocityVelRes):
    bounded_steps = True


model = BoundedVelRes
