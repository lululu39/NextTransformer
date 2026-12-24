"""Four dynamic retention gates with the same initial per-channel rates as G16."""
from nexttransformer.methods.memres_g16_momentum import GroupMomentum, frozen as frozen


class G4Momentum(GroupMomentum):
    rates = (.2, .4, .6, .8)


model = G4Momentum
