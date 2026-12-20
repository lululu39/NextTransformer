"""Use the retained memory to set the diagonal cost of each channel edit."""
from nexttransformer.methods.chordres_flat_complement_delta import FlatComplementDelta, frozen as frozen


class FlatDeltaFeedback(FlatComplementDelta):
    feedback = True


model = FlatDeltaFeedback
