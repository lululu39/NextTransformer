"""Group16 Delta ablation with the unprojected position step as key and target."""
from nexttransformer.methods.chordres_flat_delta_group16 import FlatDeltaGroup16, frozen as frozen


class FlatDeltaGroup16Raw(FlatDeltaGroup16):
    raw_step = True


model = FlatDeltaGroup16Raw
