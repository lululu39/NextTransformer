"""Share h0 as the initial memory, including its embedding gradient."""
from nexttransformer.methods.chordres_flat_group16_single_norm import (
    FlatGroup16SingleNorm, frozen as frozen,
)


class SingleNormH0(FlatGroup16SingleNorm):
    copy_position = True


model = SingleNormH0
