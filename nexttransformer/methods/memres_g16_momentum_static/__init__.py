"""Keep the four bands and learn a token-independent retention for each group."""
from nexttransformer.methods.memres_g16_momentum import GroupMomentum, frozen as frozen


class StaticMomentum(GroupMomentum):
    static_beta = True


model = StaticMomentum
