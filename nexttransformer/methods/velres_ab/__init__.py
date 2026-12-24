"""Read the last FFN’s incoming velocity with a signed coefficient predicted from each token."""
from nexttransformer.methods.velres_a import ProjectedVelRes, frozen as frozen


class ReadoutVelRes(ProjectedVelRes):
    velocity_readout = True


model = ReadoutVelRes
