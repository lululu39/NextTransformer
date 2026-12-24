"""One full-input dynamic retention gate initialized at 0.75."""
from nexttransformer.methods.memres_g16_momentum import GroupMomentum, frozen as frozen


class ScalarMomentum(GroupMomentum):
    rates = (.75,)


model = ScalarMomentum
