"""Initialize all sixteen dynamic retention gates at 0.75."""
from nexttransformer.methods.memres_g16_momentum import GroupMomentum, frozen as frozen


class UniformMomentum(GroupMomentum):
    rates = (.75,) * 16


model = UniformMomentum
