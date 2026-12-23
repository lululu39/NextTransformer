"""Four full-input retention gates with the original four initial rates."""
from nexttransformer.methods.memres_g1_momentum import CompactMomentum, frozen as frozen


class G4Momentum(CompactMomentum):
    rates = (.2, .4, .6, .8)


model = G4Momentum
