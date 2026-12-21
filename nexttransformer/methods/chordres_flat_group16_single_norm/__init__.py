"""A single normalized lookahead on the no-SoftNorm Group16 control."""
from nexttransformer.methods.chordres_flat_delta_group16 import GroupSite
from nexttransformer.methods.chordres_flat_group16_no_softnorm import FlatGroup16NoSoftNorm, frozen as frozen


class SingleNormSite(GroupSite):
    single_read_norm = True


class FlatGroup16SingleNorm(FlatGroup16NoSoftNorm):
    site_class = SingleNormSite


model = FlatGroup16SingleNorm
