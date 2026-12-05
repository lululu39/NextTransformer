"""Fixed recursive depth with shared physical Chord sites."""
from nexttransformer.methods.chordres_update_soft_force import SoftUpdateChord, frozen as frozen


class RecursiveChord(SoftUpdateChord):
    recursive = True


model = RecursiveChord
