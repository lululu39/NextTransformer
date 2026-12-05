"""Fixed recursive depth with shared physical Chord sites."""
from nexttransformer.methods.chordres_channel_groups4_beta_ladder import FourGroupChord, frozen as frozen


class RecursiveChord(FourGroupChord):
    recursive = True


model = RecursiveChord
