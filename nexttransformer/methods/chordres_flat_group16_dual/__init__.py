"""Correct the same Group16 memory candidate along x and its orthogonal update u."""
from nexttransformer.methods.chordres_flat_complement_group16 import (
    FlatComplementGroup16, GroupComplementSite, frozen as frozen,
)


class DualSite(GroupComplementSite):
    delta_correction = True


class Group16Dual(FlatComplementGroup16):
    site_class = DualSite


model = Group16Dual
