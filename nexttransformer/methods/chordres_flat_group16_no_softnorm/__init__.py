"""Use the branch output directly in every Group16 position step."""
from nexttransformer.methods.chordres_flat_delta_group16 import FlatDeltaGroup16, frozen as frozen


class FlatGroup16NoSoftNorm(FlatDeltaGroup16):
    softnorm = False


model = FlatGroup16NoSoftNorm
