"""Start Group16 memory from the same post-smear h0, with shared gradients."""
from nexttransformer.methods.chordres_flat_delta_group16 import FlatDeltaGroup16, frozen as frozen


class FlatDeltaGroup16H0(FlatDeltaGroup16):
    copy_position = True


model = FlatDeltaGroup16H0
