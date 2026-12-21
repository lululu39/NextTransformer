"""Complement with 16 full-input retention gates and a shared projection."""
from nexttransformer.methods.chordres_flat_complement import ComplementSite, FlatComplement, frozen as frozen


class GroupComplementSite(ComplementSite):
    retention_groups = 16


class FlatComplementGroup16(FlatComplement):
    site_class = GroupComplementSite


model = FlatComplementGroup16
