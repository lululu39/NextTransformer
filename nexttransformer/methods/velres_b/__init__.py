"""Add a token-dependent terminal velocity readout to the four-band VelRes baseline."""
from nexttransformer.methods.memres_g16_momentum import GroupMomentum, frozen as frozen


class VelResB(GroupMomentum):
    velocity_readout = True


model = VelResB
