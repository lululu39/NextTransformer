"""Keep the retained memory intact when filtering the new write."""
from nexttransformer.methods.chordres_flat_complement import FlatComplement, frozen as frozen


class FlatComplementIncrement(FlatComplement):
    increment_only = True


model = FlatComplementIncrement
