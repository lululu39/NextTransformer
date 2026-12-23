"""Learn 16 retention logits per write, independent of token content."""
from nexttransformer.methods.memres_g1_momentum import CompactMomentum, frozen as frozen


class StaticMomentum(CompactMomentum):
    rates = tuple(rate for rate in (.2, .4, .6, .8) for _ in range(4))
    static_beta = True


model = StaticMomentum
