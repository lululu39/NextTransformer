"""Add the incoming velocity at the last FFN to the final position before readout."""
from nexttransformer.methods.velres_a import ProjectedVelRes, frozen as frozen


class ReadoutVelRes(ProjectedVelRes):
    velocity_readout = True


model = ReadoutVelRes
