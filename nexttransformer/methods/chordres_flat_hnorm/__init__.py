"""Normalize only the stored position of Chord-flat. Keep its ambient U memory."""
from nexttransformer.methods.chordres_flat import FlatChord, frozen as frozen


class FlatHNorm(FlatChord):
    normalize_position = True


model = FlatHNorm
